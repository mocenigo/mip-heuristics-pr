#include "selection_policy.h"

#include "fj.h"
#include "fpr.h"
#include "heuristic_common.h"
#include "local_mip.h"
#include "lp_data/HighsOptions.h"
#include "mip/HighsMipSolverData.h"
#include "recombine.h"
#include "ruin_repair.h"
#include "scylla.h"

#include <array>

namespace heuristics::selection {

namespace {

// FJ and LocalMIP run in the heuristic core, on the view alone; FPR and
// Scylla also need the solver (#170).  This adapts a core runner to the
// chain's signature.
template <DispatchOutcome (*Run)(const ProblemView&, const HeuristicBudget&, ExecutionContext&,
                                 SolutionSink&)>
DispatchOutcome without_solver(HighsMipSolver& /*mipsolver*/, const ProblemView& problem,
                               const HeuristicBudget& budget, ExecutionContext& exec,
                               SolutionSink& sink) {
    return Run(problem, budget, exec, sink);
}

constexpr auto kChain = std::to_array<HeuristicConfig>({
    {
        "fj",
        kSolutionSourceFJ,
        &HighsOptionsStruct::mip_heuristic_fj_effort,
        &HighsOptionsStruct::mip_heuristic_run_feasibility_jump,
        true,
        &HighsOptionsStruct::mip_heuristic_fj_patience,
        &HighsOptionsStruct::mip_heuristic_fj_restart,
        nullptr,
        &HighsOptionsStruct::mip_heuristic_fj_personas,
        &HighsOptionsStruct::mip_heuristic_fj_exchange,
        &without_solver<&fj::run>,
    },
    {"fpr", kSolutionSourceFPR, &HighsOptionsStruct::mip_heuristic_fpr_effort, nullptr, false,
     &HighsOptionsStruct::mip_heuristic_fpr_patience, nullptr, nullptr, nullptr, nullptr,
     &fpr::run},
    {
        "local_mip",
        kSolutionSourceLocalMIP,
        &HighsOptionsStruct::mip_heuristic_local_mip_effort,
        nullptr,
        false,
        &HighsOptionsStruct::mip_heuristic_local_mip_patience,
        &HighsOptionsStruct::mip_heuristic_local_mip_restart,
        &HighsOptionsStruct::mip_heuristic_local_mip_restart_weights,
        nullptr,
        nullptr,
        &without_solver<&local_mip::run>,
    },
    {"scylla", kSolutionSourceScylla, &HighsOptionsStruct::mip_heuristic_scylla_effort, nullptr,
     false, &HighsOptionsStruct::mip_heuristic_scylla_patience, nullptr, nullptr, nullptr, nullptr,
     &scylla::run},
    // After the four whose finds make up its population (#207).
    {
        "ruin",
        kSolutionSourceRuin,
        &HighsOptionsStruct::mip_heuristic_ruin_effort,
        nullptr,
        false,
        &HighsOptionsStruct::mip_heuristic_ruin_patience,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        &without_solver<&ruin_repair::run>,
    },
    // After ruin, so it runs once the others have stalled, on a pool holding
    // what they all found (#229).
    {
        "recombine",
        kSolutionSourceRecombine,
        &HighsOptionsStruct::mip_heuristic_recombine_effort,
        nullptr,
        false,
        &HighsOptionsStruct::mip_heuristic_recombine_patience,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
        &without_solver<&recombine::run>,
    },
});

// Whether `h` runs at all under `options` (#167).
//
// The effort option is the selector: `mip_heuristic_<name>_effort` at or
// below zero means the heuristic does not run, which is the only way to
// exclude one.  It replaced `mip_heuristic_suite`, a string naming the
// heuristics to enable, and the replacement is a narrowing of two spellings
// to one rather than a new mechanism — a zero budget already declined every
// piece of work a heuristic does, down to `ProblemView`-sized setup, since
// `HeuristicBudget::disabled()` reached all four entry points (#106).  What
// the suite value added on top was the ability to say the same thing twice,
// and a string HiGHS does not validate, so a typo inside it ran a
// configuration nobody asked for.  What it is *not* is a loss of
// expressiveness: every subset of them is still selectable, as the
// zero-pattern of their continuous options, which is the form #107's search
// already used.
//
// `enable_switch`, when the entry names one, is ANDed on top: upstream's
// own `mip_heuristic_run_feasibility_jump` still means what it says, so
// setting it false disables FeasibilityJump exactly as a zero effort does.
bool entry_enabled(const HighsOptions& options, const HeuristicConfig& h) {
    if (options.*h.effort <= 0.0) {
        return false;
    }
    return h.enable_switch == nullptr || options.*h.enable_switch;
}

// The budget slice one chain entry gets on a model with `nnz` nonzeros.
//
// The heuristic's own option, sized against this model: a whole-dispatch
// total, except for FJ, whose option sizes one worker's allowance and
// therefore scales with the pool.
//
// The runner-level patience gate (issue #111).  Absolute, not
// `total / 4`: the runner's counter aggregates every worker, so a
// per-worker option is multiplied by the pool, and a whole-dispatch one is
// used as it stands.  Clamped to a quarter of `total` rather than to
// `total`, so a gate that exists fires strictly before exhaustion instead
// of coinciding with it (#116) — except at `patience_option == 0`, which is
// not a gate at all: the threshold is unbounded and no clamp applies.  See
// `patience_threshold`.
//
// FJ's option is per worker, like its effort option, so the runner-level
// gate is it times the pool size; the others are dispatch-scoped and
// `make_budget` divides them back down.  The product is taken in `double`
// and `heuristic_effort_budget` saturates on the way to `size_t`, so the top
// of the option range against a large `nnz` cannot wrap into a tiny
// threshold that stops the heuristic almost immediately.  Zero survives it,
// which is what makes "no gate" expressible from the option.
HeuristicBudget job_budget(const HighsOptions& options, const HeuristicConfig& h, std::size_t nnz,
                           std::size_t workers) {
    const size_t sized = heuristic_effort_budget(nnz, options.*h.effort);
    const size_t total = h.budget_is_per_worker ? saturating_mul(sized, workers) : sized;
    const double patience_option = options.*h.patience;
    const double patience_per_base =
        h.budget_is_per_worker ? patience_option * static_cast<double>(workers) : patience_option;
    HeuristicBudget budget =
        make_budget(total, workers, patience_threshold(nnz, patience_per_base, total));
    if (h.restart != nullptr) {
        // The record bounds the option to the enum's range.
        budget.restart = static_cast<RestartPoint>(options.*h.restart);
    }
    if (h.restart_weights != nullptr) {
        budget.randomize_restart_weights = options.*h.restart_weights;
    }
    if (h.personas != nullptr) {
        budget.fj_personas = options.*h.personas;
    }
    if (h.exchange != nullptr) {
        budget.fj_exchange = options.*h.exchange;
    }
    return budget;
}

}  // namespace

std::vector<Job> plan_fixed(const HighsOptions& options, std::size_t nnz, std::size_t workers) {
    std::vector<Job> plan;
    for (const HeuristicConfig& h : kChain) {
        if (!entry_enabled(options, h)) {
            continue;
        }
        plan.push_back(
            Job{&h, job_budget(options, h, nnz, workers), static_cast<HighsInt>(workers)});
    }
    return plan;
}

std::vector<Job> FixedPolicy::plan(const HighsOptions& options, std::size_t nnz,
                                   std::size_t workers) const {
    return plan_fixed(options, nnz, workers);
}

}  // namespace heuristics::selection
