#include "core/ventilation/pressure_fallback_solver.h"
#include "core/ventilation/pressure_ceres_trials.h"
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

    // setup が primary キャッシュと同一なら Problem を再利用
    ceres::Problem* problemPtr = nullptr;
    std::unique_ptr<ceres::Problem> ephemeral;
    if (owner_.primaryProblemReady_ && owner_.primarySetup_ &&
        &setup == owner_.primarySetup_.get()) {
        // Preserve the original cached gauge target, even if Ceres was not
        // yet materialized by the native-first primary search.
        problemPtr = &owner_.getPrimaryCeresProblem();
    } else {
        ephemeral = std::make_unique<ceres::Problem>();
        owner_.addFlowBalanceConstraints(setup, *ephemeral);
        problemPtr = ephemeral.get();
    }

    ventilation::PressureSearchSummary summary;
    PressureCeresTrials(owner_.network_, owner_.logFile_).searchPrimaryPressure(
        constants, [&]() -> ceres::Problem& { return *problemPtr; }, summary, setup,
        massBalanceMaxAbs, false, nullptr);

    const double massBalanceRelative = effectiveVentilationBalanceRelativeTolerance(constants);
    auto eval = flowEval_.evaluatePressureSolution(
        flowEval_.extractVertexPressures(setup.pressures, setup.vertexToParameterIndexVec),
        massBalanceMaxAbs, /*keepBranchFlows=*/true, massBalanceRelative);
    {
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(6);
        oss << "[Fallback] warm-start 評価 | ceres_cost=" << summary.final_cost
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
                                       "fallback_warmstart", summary.num_successful_steps, /*usedFallback=*/true);
}
