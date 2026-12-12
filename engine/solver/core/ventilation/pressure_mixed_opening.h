#pragma once

#include "core/ventilation/pressure_solver_internal.h"
#include "core/ventilation/pressure_flow_eval.h"

#include <optional>

// 開口枝の風量を未知にした再試行。流量式と合否条件は変えない。
class PressureMixedOpeningSolver {
public:
    explicit PressureMixedOpeningSolver(PressureSolver::Impl& owner);

    std::optional<PressureSolveResult> tryMixedOpeningPressure(
        const SimulationConstants& constants,
        const PressureSolver::Impl::SolverSetup& setup,
        const PressureMap& seed,
        double tolerance);

private:
    PressureSolver::Impl& owner_;
    PressureFlowEval flowEval_;
};
