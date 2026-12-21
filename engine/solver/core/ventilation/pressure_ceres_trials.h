#pragma once

#include "core/ventilation/pressure_solver_internal.h"
#include "core/ventilation/pressure_flow_eval.h"

#include "core/ventilation/pressure_search_summary.h"
#include <ceres/ceres.h>

#include <functional>
#include <iosfwd>
#include <string>

class VentilationNetwork;
namespace ventilation { class PressureNewtonCache; }

// Ceres 試行の実行（①〜⑦の並びと残差式は変えない）。
class PressureCeresTrials {
public:
    using SolverSetup = PressureSolverSetup;

    struct TrialResult {
        bool converged = false;
        double usedTolerance = 0.0;
    };

    PressureCeresTrials(VentilationNetwork& network, std::ostream& logFile);

    void searchPrimaryPressure(const SimulationConstants& constants,
                               const std::function<ceres::Problem&()>& fallbackProblem,
                               ventilation::PressureSearchSummary& summary,
                               SolverSetup& setup,
                               double massBalanceMaxAbs,
                               bool refineForCoupling,
                               ventilation::PressureNewtonCache* cache);

    TrialResult runSolverTrial(const std::string& startLog,
                               const std::string& successLog,
                               ceres::Problem& problem,
                               ventilation::PressureSearchSummary& summary,
                               double successTolerance,
                               const std::function<void(ceres::Solver::Options&)>& configureOptions,
                               std::function<void(const std::string&)> logger = {},
                               bool normalizeFlowResiduals = false);
    TrialResult runTwoStageRelaxation(
        const SimulationConstants& constants,
        ceres::Problem& problem,
        ventilation::PressureSearchSummary& summary,
        const std::string& labelStage1,
        const std::string& labelStage2,
        const std::function<void(const ventilation::PressureSearchSummary&)>& afterStage1,
        std::function<void(const std::string&)> logger = {});
    TrialResult runUltraPreciseTrial(
        const SimulationConstants& constants,
        ceres::Problem& problem,
        ventilation::PressureSearchSummary& summary,
        const std::string& labelTiming,
        double referenceCost,
        const std::function<void(double)>& onTolerance,
        std::function<void(const std::string&)> logger = {});

private:
    void logCeresTiming(const std::string& label,
                        const ceres::Solver::Summary& summary,
                        std::function<void(const std::string&)> logger = {});

    VentilationNetwork& network_;
    std::ostream& logFile_;
    PressureFlowEval flowEval_;
};
