#include "heuristic_context.h"
#include "lp_data/HighsOptions.h"
#include "selection_policy.h"

#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

// ===================================================================
// The selection plan is "what runs, in what order, with how much"
//
// `run_sequential` used to walk `kChain` itself and size every budget
// inline.  P1 of PLAN_highs_heuristics.md lifts exactly that into
// `selection::plan_fixed`, and these cases pin the two things the refactor
// must not have moved: the order (a filtered walk over the table, not a
// hand-kept sequence of `if`s) and the arithmetic (the literals below are
// what the pre-refactor loop produced, computed by hand from
// `heuristic_effort_budget`, `patience_threshold` and `make_budget`).
//
// Everything here is a pure function of options, `nnz` and the worker
// count — no solver, no clock — which is the property that made the split
// worth doing: a policy is testable without solving anything.
//
// The numbers are for `nnz = 1024`, so one unit of effort buys
// `nnz << 10` = 1,048,576 effort units.
namespace {

using heuristics::selection::FixedPolicy;
using heuristics::selection::Job;

constexpr std::size_t kTestNnz = 1024;
constexpr std::size_t kTestWorkers = 4;
constexpr std::size_t kNoGate = std::numeric_limits<std::size_t>::max();

std::vector<std::string> plan_names(const std::vector<Job>& plan) {
    std::vector<std::string> names;
    names.reserve(plan.size());
    for (const Job& job : plan) {
        names.emplace_back(job.spec->name);
    }
    return names;
}

// Non-null on success; the cases below fail on a missing entry rather than
// indexing off the end.
const Job* find_job(const std::vector<Job>& plan, const std::string& name) {
    for (const Job& job : plan) {
        if (name == job.spec->name) {
            return &job;
        }
    }
    return nullptr;
}

// A `plan` entry that must be there: the tests below dereference these, and a
// missing entry has to fail an assertion rather than reach a nullptr.
const Job& require_job(const std::vector<Job>& plan, const std::string& name) {
    REQUIRE(find_job(plan, name) != nullptr);
    return *find_job(plan, name);
}

}  // namespace

TEST_CASE("selection: the fixed plan is the enabled chain in table order", "[selection]") {
    HighsOptions options;

    // (a) the shipped defaults: FJ, FPR and LocalMIP on, the other three
    // zeroed by their effort defaults.
    const std::vector<Job> defaults = FixedPolicy{}.plan(options, kTestNnz, kTestWorkers);
    REQUIRE(plan_names(defaults) == std::vector<std::string>{"fj", "fpr", "local_mip"});
    const auto expected_workers = static_cast<HighsInt>(kTestWorkers);
    for (const Job& job : defaults) {
        REQUIRE(job.workers == expected_workers);
    }

    // (b) two entries on, and they keep chain order rather than an
    // enabling order.
    options.mip_heuristic_fj_effort = 0.0;
    options.mip_heuristic_local_mip_effort = 0.0;
    options.mip_heuristic_ruin_effort = 0.5;
    options.mip_heuristic_ruin_patience = 0.2;
    REQUIRE(plan_names(FixedPolicy{}.plan(options, kTestNnz, kTestWorkers)) ==
            std::vector<std::string>{"fpr", "ruin"});

    // (c) nothing on: the empty plan is what `run_sequential` returns on
    // before it builds the CSC.
    options.mip_heuristic_fpr_effort = 0.0;
    options.mip_heuristic_ruin_effort = 0.0;
    REQUIRE(FixedPolicy{}.plan(options, kTestNnz, kTestWorkers).empty());
    // (d) and the exact call `run_sequential` makes for that test: with
    // `nnz = 0` and one worker.  Membership reads options only, so a plan
    // that is empty at the real size must be empty here too — this is the
    // assertion that pins the invariant the early return relies on.
    REQUIRE(FixedPolicy{}.plan(options, 0, 1).empty());

    // (e) nnz-independence needs a plan that is *not* empty to mean anything:
    // the same default options must give the same names at 0 and at the real
    // size, since membership reads `entry_enabled(options)` alone.
    const std::vector<std::string> at_size =
        plan_names(FixedPolicy{}.plan(HighsOptions{}, kTestNnz, kTestWorkers));
    const std::vector<std::string> at_zero = plan_names(FixedPolicy{}.plan(HighsOptions{}, 0, 1));
    REQUIRE(!at_size.empty());
    REQUIRE(at_zero == at_size);
}

TEST_CASE("selection: budgets are the pre-refactor arithmetic", "[selection]") {
    // nnz = 1024, workers = 4.
    const std::vector<Job> plan = FixedPolicy{}.plan(HighsOptions{}, kTestNnz, kTestWorkers);

    // Defaults: fj_effort 0.3317, fpr_effort 3.161, local_mip_effort 3.2865,
    // fpr_patience 0.3372, local_mip_patience 3.1943; fj_patience 0 (no gate).
    const Job* fj = find_job(plan, "fj");
    const Job* fpr = find_job(plan, "fpr");
    const Job* local_mip = find_job(plan, "local_mip");
    REQUIRE(fj != nullptr);
    REQUIRE(fpr != nullptr);
    REQUIRE(local_mip != nullptr);
    REQUIRE(fj->budget.total == 1391248);      // 0.3317 * 2^20 * 4 workers
    REQUIRE(fj->budget.per_worker == 347812);  // 0.3317 * 2^20
    REQUIRE(fj->budget.attempt_cap == 34781);  // total / (N * 10)
    REQUIRE(fj->budget.stale == kNoGate);      // patience 0: no gate, no clamp
    REQUIRE(fj->budget.worker_stale == kNoGate / kTestWorkers);
    REQUIRE(fpr->budget.total == 3314548);              // 3.161 * 2^20
    REQUIRE(fpr->budget.per_worker == 828637);          // total / 4
    REQUIRE(fpr->budget.attempt_cap == 82863);          // total / 40
    REQUIRE(fpr->budget.stale == 353579);               // 0.3372 * 2^20, under the total/4 clamp
    REQUIRE(fpr->budget.worker_stale == 88394);         // stale / 4
    REQUIRE(local_mip->budget.total == 3446145);        // 3.2865 * 2^20
    REQUIRE(local_mip->budget.per_worker == 861536);    // total / 4
    REQUIRE(local_mip->budget.attempt_cap == 86153);    // total / 40
    REQUIRE(local_mip->budget.stale == 861536);         // 3.1943 * 2^20 clamped to total / 4
    REQUIRE(local_mip->budget.worker_stale == 215384);  // stale / 4

    // Only FPR (3.161) and ruin (0.5 effort, 0.2 patience) enabled:
    // fpr_effort/patience sit at their defaults, so FPR's slice is the one
    // above unchanged — ruin's is the new arithmetic.
    HighsOptions ruin_only;
    ruin_only.mip_heuristic_fj_effort = 0.0;
    ruin_only.mip_heuristic_local_mip_effort = 0.0;
    ruin_only.mip_heuristic_ruin_effort = 0.5;
    ruin_only.mip_heuristic_ruin_patience = 0.2;
    const std::vector<Job> ruin_plan = FixedPolicy{}.plan(ruin_only, kTestNnz, kTestWorkers);
    REQUIRE(plan_names(ruin_plan) == std::vector<std::string>{"fpr", "ruin"});
    const Job* ruin = find_job(ruin_plan, "ruin");
    REQUIRE(ruin != nullptr);
    REQUIRE(require_job(ruin_plan, "fpr").budget.total == 3314548);
    REQUIRE(ruin->budget.total == 524288);        // 0.5 * 2^20
    REQUIRE(ruin->budget.per_worker == 131072);   // total / 4
    REQUIRE(ruin->budget.attempt_cap == 13107);   // total / 40
    REQUIRE(ruin->budget.stale == 131072);        // 0.2 * 2^20, under the clamp
    REQUIRE(ruin->budget.worker_stale == 32768);  // stale / 4
}

TEST_CASE("selection: FJ's option sizes one worker, the others the dispatch", "[selection]") {
    // The scope flag is the whole difference: FJ's `nnz << 10` per unit of
    // effort is what vanilla HiGHS gives its single FJ thread, so it is
    // granted to each worker, while FPR's is a dispatch total that
    // `make_budget` divides back down.
    const std::vector<Job> one = FixedPolicy{}.plan(HighsOptions{}, kTestNnz, 1);
    const std::vector<Job> four = FixedPolicy{}.plan(HighsOptions{}, kTestNnz, 4);
    const std::vector<Job> eight = FixedPolicy{}.plan(HighsOptions{}, kTestNnz, 8);

    const Job& fj1 = require_job(one, "fj");
    const Job& fj4 = require_job(four, "fj");
    const Job& fj8 = require_job(eight, "fj");
    REQUIRE(fj1.budget.total == 347812);
    REQUIRE(fj4.budget.total == kTestWorkers * 347812);
    REQUIRE(fj8.budget.total == 2 * kTestWorkers * 347812);
    // ... and one worker's allowance never depends on the pool.
    REQUIRE(fj1.budget.per_worker == 347812);
    REQUIRE(fj4.budget.per_worker == 347812);
    REQUIRE(fj8.budget.per_worker == 347812);

    // FPR: same dispatch total at every width, divided across the workers.
    REQUIRE(require_job(one, "fpr").budget.total == 3314548);
    REQUIRE(require_job(four, "fpr").budget.total == 3314548);
    REQUIRE(require_job(eight, "fpr").budget.total == 3314548);
    REQUIRE(require_job(eight, "fpr").budget.per_worker == 3314548 / 8);
}

TEST_CASE("selection: the upstream FJ switch removes the entry", "[selection]") {
    // `mip_heuristic_run_feasibility_jump` is ANDed on top of
    // `mip_heuristic_fj_effort`, which is still at its default: a false
    // switch means "fj is not in the plan", not "fj runs with a zero budget".
    HighsOptions options;
    options.mip_heuristic_run_feasibility_jump = false;
    REQUIRE(options.mip_heuristic_fj_effort > 0.0);
    REQUIRE(plan_names(FixedPolicy{}.plan(options, kTestNnz, kTestWorkers)) ==
            std::vector<std::string>{"fpr", "local_mip"});
}

TEST_CASE("selection: FJ's patience option scales with the pool like its effort", "[selection]") {
    // Both of FJ's options are per worker (#111): the gate is `patience * N`
    // before the quarter-of-total clamp, and the clamp binds at both widths.
    // 0.2 is chosen so the scaling is visible: without the `* workers`, four
    // workers would give `0.2 * 2^20 = 209715`, which is under the clamp and
    // so would not reach 347812 - deleting the scaling fails this test.
    HighsOptions options{};
    options.mip_heuristic_fj_patience = 0.2;
    const std::vector<Job> plan1 = FixedPolicy{}.plan(options, kTestNnz, 1);
    const std::vector<Job> plan4 = FixedPolicy{}.plan(options, kTestNnz, 4);
    const Job& one = require_job(plan1, "fj");
    const Job& four = require_job(plan4, "fj");
    REQUIRE(one.budget.total == 347812);
    REQUIRE(one.budget.stale == 86953);  // min(0.2 * 2^20, 347812 / 4)
    REQUIRE(four.budget.total == kTestWorkers * 347812);
    REQUIRE(four.budget.stale == 347812);  // min(0.2 * 4 * 2^20, total / 4)
    REQUIRE(four.budget.worker_stale == 347812 / 4);
}

TEST_CASE("selection: restart and FJ's flags ride on the job's budget", "[selection]") {
    // Swapping the four `if (h.x != nullptr)` blocks in `job_budget` for the
    // wrong pointer leaves the plan looking right and the budget silently
    // default, which is what these assert.
    HighsOptions options;
    options.mip_heuristic_fj_restart = static_cast<HighsInt>(RestartPoint::kHybrid);
    options.mip_heuristic_fj_personas = true;
    options.mip_heuristic_fj_exchange = false;
    options.mip_heuristic_local_mip_restart = static_cast<HighsInt>(RestartPoint::kBest);
    options.mip_heuristic_local_mip_restart_weights = true;
    const std::vector<Job> plan = FixedPolicy{}.plan(options, kTestNnz, kTestWorkers);
    const Job& fj = require_job(plan, "fj");
    REQUIRE(fj.budget.restart == RestartPoint::kHybrid);
    REQUIRE(fj.budget.fj_personas);
    const Job& local_mip = require_job(plan, "local_mip");
    REQUIRE(local_mip.budget.restart == RestartPoint::kBest);
    REQUIRE(local_mip.budget.randomize_restart_weights);
    REQUIRE(!local_mip.budget.fj_personas);

    // `fj_exchange` needs its own plan: both flags default to false, so a
    // `REQUIRE(!...)` on either one passes even when the field is never
    // written.  Each is asserted true from an options struct where only it
    // is set.
    HighsOptions exchange_only;
    exchange_only.mip_heuristic_fj_exchange = true;
    exchange_only.mip_heuristic_fj_personas = false;
    const std::vector<Job> plan2 = FixedPolicy{}.plan(exchange_only, kTestNnz, kTestWorkers);
    REQUIRE(require_job(plan2, "fj").budget.fj_exchange);
    REQUIRE(!require_job(plan2, "fj").budget.fj_personas);
}
