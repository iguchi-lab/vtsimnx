#pragma once

#include "core/ventilation/pressure_mixed_passive.h"
#include "core/ventilation/pressure_solver_internal.h"
#include <iosfwd>
#include <optional>

class VentilationNetwork;
class PressureFlowEval;

namespace ventilation {
struct NativeMixedPassiveCandidate {
    std::vector<double> pressures;
    PressureSolverSetup::AcceptedEvaluation accepted;
};
struct NativeMixedPassiveTrial {
    MixedPassiveResult result;
    std::optional<NativeMixedPassiveCandidate> candidate;
};

// Read-only trial. Never changes parameter storage or the network's state.
// Only the original forward flow/physical evaluator may authorize its output.
NativeMixedPassiveTrial tryNativeMixedPassive(
    VentilationNetwork& network, PressureFlowEval& flow,
    const PressureSolverSetup& setup, const SimulationConstants& constants,
    double massBalanceMaxAbs, std::ostream& log);
} // namespace ventilation
