#include "core/ventilation/pressure_search.h"
#include "core/ventilation/pressure_fallback_solver.h"
#include "core/ventilation/pressure_solver_internal.h"
#include "network/ventilation_network.h"
#include "utils/utils.h"

#include <cmath>
#include <iomanip>
#include <memory>
#include <sstream>
#include <utility>

std::optional<PressureSolveResult> PressureFallbackSolver::tryPrimaryWarmStart(
        const SimulationConstants& constants,
        SolverSetup& setup,
        const PressureMap& seedPressures,
        double massBalanceMaxAbs) {
    for (size_t i = 0; i < setup.nodeNames.size(); ++i) {
        auto it = seedPressures.find(setup.nodeNames[i]);
        if (it != seedPressures.end() && std::isfinite(it->second)) {
            setup.pressures[i] = it->second;
        }
    }

    // Reuse the original gauge targets without enabling the primary fan search.
    const bool cached = owner_.primaryProblemReady_ && &setup == owner_.primarySetup_.get();
    ventilation::PressureNewtonProblem ephemeral;
    if (!cached) ephemeral = owner_.buildNativeProblem(setup, setup.incidentEdgesByVertex);
    const auto& problem = cached ? owner_.primaryNative_ : ephemeral;

    ventilation::PressureSearchSummary summary;
    PressureSearch(owner_.network_, owner_.logFile_).searchPrimaryPressure(
        constants, problem, summary, setup,
        massBalanceMaxAbs, false, nullptr);

    const double massBalanceRelative = effectiveVentilationBalanceRelativeTolerance(constants);
    auto eval = flowEval_.evaluatePressureSolution(
        flowEval_.extractVertexPressures(setup.pressures, setup.vertexToParameterIndexVec),
        massBalanceMaxAbs, /*keepBranchFlows=*/true, massBalanceRelative);
    {
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(6);
        oss << "[Fallback] warm-start 評価 | native_cost=" << summary.final_cost
            << " | mass_maxAbs=" << (eval.flowOk ? eval.solvedNodeMetrics.maxAbs : -1.0)
            << " | mass_tol=" << massBalanceMaxAbs
            << " | flow_ok=" << (eval.flowOk ? 1 : 0)
            << " | accepted=" << (eval.accepted ? 1 : 0);
        writeDomainLog(owner_.logFile_, "圧力", oss.str());
    }
    if (!eval.accepted) {
        return std::nullopt;
    }
    owner_.network_.setLastPressureConverged(true);
    return makeEvaluatedPressureResult(flowEval_.extractPressures(setup.pressures, setup.nodeNames),
                                       std::move(eval),
                                       "fallback_warmstart", /*usedFallback=*/true);
}
