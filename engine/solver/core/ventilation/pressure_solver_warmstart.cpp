#include "core/ventilation/pressure_solver_impl.h"
#include "core/ventilation/pressure_ceres_trials.h"
#include "core/ventilation/pressure_solver_internal.h"
#include "network/ventilation_network.h"
#include "utils/utils.h"

#include <cmath>
#include <iomanip>
#include <memory>
#include <sstream>
#include <utility>

std::optional<PressureSolver::Impl::SolverResult> PressureSolver::Impl::tryPrimaryWarmStart(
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
    if (primaryProblemReady_ && primaryProblem_ && primarySetup_ && &setup == primarySetup_.get()) {
        problemPtr = primaryProblem_.get();
    } else {
        ephemeral = std::make_unique<ceres::Problem>();
        addFlowBalanceConstraints(setup, *ephemeral);
        problemPtr = ephemeral.get();
    }

    ceres::Solver::Summary summary;
    PressureCeresTrials(*this).searchPrimaryPressure(
        constants, *problemPtr, summary, setup, massBalanceMaxAbs);

    PressureMap pressureMap = extractPressures(setup.pressures, setup.nodeNames);
    auto eval = evaluatePressureSolution(pressureMap, massBalanceMaxAbs, /*keepBranchFlows=*/true);
    {
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(6);
        oss << "[Fallback] warm-start 評価 | ceres_cost=" << summary.final_cost
            << " | mass_maxAbs=" << (eval.flowOk ? eval.solvedNodeMetrics.maxAbs : -1.0)
            << " | mass_tol=" << massBalanceMaxAbs
            << " | flow_ok=" << (eval.flowOk ? 1 : 0)
            << " | accepted=" << (eval.accepted ? 1 : 0);
        writeDomainLog(logFile_, "圧力", oss.str());
    }
    if (!eval.accepted) {
        return std::nullopt;
    }
    network_.setLastPressureConverged(true);
    return makeEvaluatedPressureResult(std::move(pressureMap), std::move(eval),
                                       "fallback_warmstart", summary, /*usedFallback=*/true);
}
