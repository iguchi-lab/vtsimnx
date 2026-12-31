#pragma once

#include "core/coupled_solver.h"
#include <array>

namespace coupled_solver::test {
// Independent two-row fixture. Entries are Rp, Rt, Jpp, Jpt, Jtp, Jtt.
std::array<double,6> roomLinearization(VentilationNetwork&, ThermalNetwork&,
                                       const SimulationConstants&, double pressure, double temperature);
// Exercises the complete assembled residual, including eliminated water and
// wall rows. Numerical differences are confined to the C++ test build.
void checkReducedJacobian(VentilationNetwork& vent, ThermalNetwork& thermal,
                          const SimulationConstants& constants, bool duct = false,
                          bool limited = false, HumidityNetwork* humidity = nullptr);
// Verify one-sided sensitivity of an exactly stagnant pressure-driven branch.
void checkZeroFlowWaterJacobian(VentilationNetwork& vent, ThermalNetwork& thermal,
                                const SimulationConstants& constants, std::string_view kind, double flow);
// Storage-free trace-flow mixing uses the inflow balance despite a small pressure defect.
void checkTraceFlowMixing(VentilationNetwork&, ThermalNetwork&, const SimulationConstants&);
}
