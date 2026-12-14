#pragma once

#include "core/ventilation/pressure_solver_internal.h"
#include "core/ventilation/pressure_flow_eval.h"

#include <iosfwd>
#include <optional>

class VentilationNetwork;

// 開口枝の風量を未知にした再試行。流量式と合否条件は変えない。
class PressureMixedOpeningSolver {
public:
    PressureMixedOpeningSolver(VentilationNetwork& network, std::ostream& logFile);

    std::optional<PressureSolveResult> tryMixedOpeningPressure(
        const SimulationConstants& constants,
        const PressureSolverSetup& setup,
        const VertexPressures& seed,
        double tolerance);

private:
    VentilationNetwork& network_;
    std::ostream& logFile_;
    PressureFlowEval flowEval_;
};
