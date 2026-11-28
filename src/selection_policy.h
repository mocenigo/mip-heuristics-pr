#pragma once

#include "heuristic_context.h"

#include <cstddef>
#include <vector>

class HighsMipSolver;
class HighsOptions;
class SolutionSink;
struct HighsOptionsStruct;

// What runs, in what order, with how much budget: the selector, separated
// from the runner that executes it (`run_sequential` in mode_dispatch.cpp)
// and from the per-heuristic code that decides how each one runs.
//
// There is one policy today, `FixedPolicy`, which reproduces the chain
// `run_sequential` used to compute inline: same order, same budgets, same
// set of enabled entries.  The split exists so a later policy can be
// swapped in behind `SelectionPolicy::plan` without touching the runner;
// P1 of PLAN_highs_heuristics.md is behaviour preservation, so nothing
// here may change what a default solve runs.
namespace heuristics::selection {

// One heuristic's entry in the fixed FJ -> FPR -> LocalMIP -> Scylla
// -> ruin -> recombine chain.  `plan_fixed` is a filtered walk over the
// table in selection_policy.cpp; the four near-identical
// `if (enabled && !deadline) { ... }` blocks it replaced were the last
// place a fifth heuristic would have had to be wired in by hand.
//
// It lives here rather than in mode_dispatch.cpp because a `Job` names its
// entry by pointer and the policy is the only thing that may order or
// filter them: the runner reads what the plan gave it.
struct HeuristicConfig {
    const char* name;
    // kSolutionSource* tag the sink attributes this heuristic's solutions
    // with, so the HiGHS log credits the right finder.
    int source_tag;
    // This entry's effort-budget multiplier option, which is also what
    // selects it: at or below zero the heuristic does not run (#167).
    double HighsOptionsStruct::* effort;
    // An upstream `mip_heuristic_run_*` switch that additionally has to be
    // true, or null when the entry answers to its effort option alone.
    // Only FJ names one: `mip_heuristic_run_feasibility_jump` is HiGHS's
    // own switch for the heuristic ours replaces, so it keeps its meaning
    // rather than becoming a dead option on a patched binary.  The other
    // five upstream switches (rens, rins, root_reduced_cost, shifting,
    // zi_round) name heuristics we do not touch.
    const bool HighsOptionsStruct::* enable_switch;
    // Whether that option sizes one *worker's* allowance rather than the
    // whole dispatch.  Only FJ sets it: vanilla HiGHS gives its single FJ
    // thread `nnz << 10` steps, and each of our N workers matches that, so
    // FJ's dispatch total scales with the worker count where the other
    // three are divided across it by `make_budget`.  It governs the
    // patience option too — that value is expressed in the same scope as
    // the effort option it sits next to.  Spelled out rather than
    // `per_worker`, which in this translation unit already means
    // `HeuristicBudget::per_worker` — a size_t budget, not a flag.
    bool budget_is_per_worker;
    // This entry's patience option, as a multiple of `nnz << 10` -- the
    // same unit as `effort` above, so the two are directly comparable and
    // `patience < effort` is legible without a conversion (#116; an option
    // since #106, absolute since #111).
    // **0 means no gate at all** — see `patience_threshold`.
    double HighsOptionsStruct::* patience;
    // `mip_heuristic_<name>_restart`, a `RestartPoint`, for the two
    // heuristics whose workers the runner rebuilds from a point (#200); null
    // for FPR, Scylla, ruin and recombine.  `restart_weights` is LocalMIP's alone.
    HighsInt HighsOptionsStruct::* restart;
    bool HighsOptionsStruct::* restart_weights;
    // `mip_heuristic_fj_personas` (#206) and `mip_heuristic_fj_exchange`
    // (#218), FJ's alone; null for the rest.
    bool HighsOptionsStruct::* personas;
    bool HighsOptionsStruct::* exchange;
    DispatchOutcome (*run)(HighsMipSolver&, const ProblemView&, const HeuristicBudget&,
                           ExecutionContext&, SolutionSink&);
};

// One dispatch the runner is to make: which entry, with what budget, on
// how many workers.  `budget` is the whole `HeuristicBudget` slice
// `run_sequential` used to build inline, so the runner does no option
// arithmetic at all — and `workers` is the share the policy grants, which
// for `FixedPolicy` is the whole pool, as before.
struct Job {
    const HeuristicConfig* spec;
    HeuristicBudget budget;
    HighsInt workers;
};

// The enabled `kChain` entries, in chain order, each with the budget the
// pre-P1 `run_sequential` loop computed for it.
//
// `nnz` is the model's nonzero count: every budget is `effort * (nnz << 10)`
// scaled (heuristic_common.h), so a plan cannot be computed from the
// options alone.  It is passed rather than read from a `ProblemView`
// because the caller that only wants to know whether *anything* is enabled
// has no view yet — see the early return in `run_sequential`, which must
// stay ahead of the CSC build.  `workers` must be at least 1: `make_budget`
// divides per worker, so 0 has no meaning here and is the caller's bug.
[[nodiscard]] std::vector<Job> plan_fixed(const HighsOptions& options, std::size_t nnz,
                                          std::size_t workers);

// The only place that knows about ordering.  `plan` is a pure function of
// the options, the model size and the worker count: no solver state, no
// clock, no history.  That is what makes a policy unit-testable without
// solving anything, and what keeps `Threads=1` and `Threads=8` traces
// comparable for a deterministic policy.
class SelectionPolicy {
public:
    virtual ~SelectionPolicy() = default;
    [[nodiscard]] virtual std::vector<Job> plan(const HighsOptions& options, std::size_t nnz,
                                                std::size_t workers) const = 0;
};

// Today's policy: chain order, today's arithmetic.
struct FixedPolicy : SelectionPolicy {
    [[nodiscard]] std::vector<Job> plan(const HighsOptions& options, std::size_t nnz,
                                        std::size_t workers) const override;
};

}  // namespace heuristics::selection
