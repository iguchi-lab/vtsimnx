#pragma once

#include "core/ventilation/pressure_solver_internal.h"
#include "core/ventilation/pressure_flow_eval.h"

#include <ceres/ceres.h>

#include <functional>
#include <string>

// Ceres 試行の実行（①〜⑦の並びと残差式は変えない）。
class PressureCeresTrials {
public:
    using Impl = PressureSolver::Impl;
    using SolverSetup = PressureSolverSetup;

    struct TrialResult {
        bool converged = false;
        double usedTolerance = 0.0;
    };

    explicit PressureCeresTrials(Impl& owner);

    void searchPrimaryPressure(const SimulationConstants& constants,
                               ceres::Problem& problem,
                               ceres::Solver::Summary& summary,
                               SolverSetup& setup,
                               double massBalanceMaxAbs,
                               bool refineForCoupling = false);

    TrialResult runSolverTrial(const std::string& startLog,
                               const std::string& successLog,
                               ceres::Problem& problem,
                               ceres::Solver::Summary& summary,
                               double successTolerance,
                               const std::function<void(ceres::Solver::Options&)>& configureOptions,
                               std::function<void(const std::string&)> logger = {},
                               bool normalizeFlowResiduals = false);
    TrialResult runTwoStageRelaxation(
        const SimulationConstants& constants,
        ceres::Problem& problem,
        ceres::Solver::Summary& summary,
        const std::string& labelStage1,
        const std::string& labelStage2,
        const std::function<void(const ceres::Solver::Summary&)>& afterStage1,
        std::function<void(const std::string&)> logger = {});
    TrialResult runUltraPreciseTrial(
        const SimulationConstants& constants,
        ceres::Problem& problem,
        ceres::Solver::Summary& summary,
        const std::string& labelTiming,
        double referenceCost,
        const std::function<void(double)>& onTolerance,
        std::function<void(const std::string&)> logger = {});

private:
    void logCeresTiming(const std::string& label,
                        const ceres::Solver::Summary& summary,
                        std::function<void(const std::string&)> logger = {});

    Impl& owner_;
    PressureFlowEval flowEval_;
};
