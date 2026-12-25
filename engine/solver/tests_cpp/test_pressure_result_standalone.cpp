#include "core/ventilation/pressure_solver_internal.h"
#include <stdexcept>
#include <type_traits>
#include "core/ventilation/pressure_search_summary.h"
static_assert(std::is_trivially_copyable_v<ventilation::PressureSearchSummary>);

int main() {
    PressureSolverSetup setup;
    setup.pressures = {2.0};
    for (bool accepted : {false, true}) {
        ventilation::PressureSolutionEvaluation evaluation;
        evaluation.accepted = accepted;
        evaluation.solvedNodeMetrics.maxAbs = accepted ? 1e-10 : 1e-2;
        evaluation.allNodeBalances["room"] = evaluation.solvedNodeMetrics.maxAbs;
        evaluation.branchFlows["branch"] = .2;
        auto result = makeEvaluatedPressureResult({{"room", setup.pressures[0]}},
            std::move(evaluation), "fallback_warmstart", true);
        if (result.accepted != accepted || result.usedFallback != accepted ||
            result.ceresIterations != 0 || result.ceresCalls != 0 ||
            result.method != (accepted ? "fallback_warmstart" : "") ||
            result.pressures.at("room") != 2.0 || result.branchFlows.at("branch") != .2 ||
            result.balances.at("room") != result.metrics.maxAbs)
            throw std::runtime_error("Physical acceptance must determine result metadata");
    }
}
