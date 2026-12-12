#pragma once

// PressureSolver 実装詳細（Ceres 依存）。ventilation 実装 .cpp からのみ include する。

#include "core/ventilation/pressure_solver.h"

#include <ceres/ceres.h>
#include <memory>
#include <optional>

struct PressureSolverSetup;
class PressureFallbackSolver;
class PressureCeresTrials;
class PressureMixedOpeningSolver;

struct PressureSolver::Impl {
    using SolverResult = PressureSolveResult; // 内部は詳細結果を返す

    Impl(VentilationNetwork& network, std::ostream& logFile);

    VentilationNetwork& network_;
    std::ostream& logFile_;

    friend class PressureFallbackSolver;
    friend class PressureCeresTrials;
    friend class PressureMixedOpeningSolver;

    void setInitialPressures(std::vector<double>& pressures,
                           const std::vector<std::string>& nodeNames);
    bool initializeSolverSetup(PressureSolverSetup& setup);
    void addFlowBalanceConstraints(const PressureSolverSetup& setup, ceres::Problem& problem);

    std::optional<SolverResult> runFallbackLoop(
        const SimulationConstants& constants,
        PressureSolverSetup& setup,
        ceres::Solver::Summary& summary);

    SolverResult solvePressures(const SimulationConstants& constants, bool refineForCoupling);

    // 同一 PressureSolver 寿命内（構造シグネチャ不変）で primary Problem を再利用
    bool ensurePrimaryProblemCached();
    bool primaryProblemReady_ = false;
    std::unique_ptr<PressureSolverSetup> primarySetup_;
    std::unique_ptr<ceres::Problem> primaryProblem_;
};
