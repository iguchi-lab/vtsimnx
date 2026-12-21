#pragma once
#include "core/ventilation/pressure_mixed_passive_network.h"
#include "core/ventilation/pressure_newton.h"

namespace ventilation {
struct FanCoordinateTrial {
    bool attempted = false;
    int iterations = 0; // coordinate sweeps plus the subsequent native steps
    PressureNewtonResult solve;
    std::optional<NativeMixedPassiveCandidate> candidate;
};

// Native alternative for passively connected networks with fan curves. Uses the exact
// forward law for coordinate brackets, then the existing strict Newton/LM.
// A temporary floating-component gauge only seeds the full solver;
// rejected trials restore every original pressure.
FanCoordinateTrial tryFanCoordinatePressure(
    VentilationNetwork& network, PressureFlowEval& flow,
    PressureSolverSetup& setup, const SimulationConstants& constants,
    double massBalanceMaxAbs, PressureNewtonCache& cache, std::ostream& log);
} // namespace ventilation
