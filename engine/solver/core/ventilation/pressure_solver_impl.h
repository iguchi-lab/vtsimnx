#pragma once

// PressureSolver 実装詳細（Ceres 依存）。ventilation 実装 .cpp からのみ include する。

#include "core/ventilation/pressure_solver.h"
#include "core/ventilation/pressure_newton.h"

#include <ceres/ceres.h>
#include <memory>

struct PressureSolverSetup;
class PressureFallbackSolver;

struct PressureSolver::Impl {
    using SolverResult = PressureSolveResult; // 内部は詳細結果を返す

    Impl(VentilationNetwork& network, std::ostream& logFile);

    VentilationNetwork& network_;
    std::ostream& logFile_;

    friend class PressureFallbackSolver;

    void setInitialPressures(std::vector<double>& pressures,
                           const std::vector<std::string>& nodeNames);
    bool initializeSolverSetup(PressureSolverSetup& setup);
    // Legacy ephemeral Ceres warm-start fallback retains its original assembly.
    void addFlowBalanceConstraints(const PressureSolverSetup& setup, ceres::Problem& problem);
    ventilation::PressureNewtonProblem buildPrimaryNativeProblem(const PressureSolverSetup& setup);
    ceres::Problem& getPrimaryCeresProblem();

    SolverResult solvePressures(const SimulationConstants& constants, bool refineForCoupling);

    // 同一 PressureSolver 寿命内（構造シグネチャ不変）で native Problem を再利用。
    // Ceresはnative候補が不採用のときだけ同じ残差行から組み立てる。
    bool ensurePrimaryProblemCached();
    bool primaryProblemReady_ = false;
    std::unique_ptr<PressureSolverSetup> primarySetup_;
    ventilation::PressureNewtonProblem primaryNative_;
    std::unique_ptr<ceres::Problem> primaryProblem_;
    std::unique_ptr<ventilation::PressureNewtonCache> primaryNewton_;
};
