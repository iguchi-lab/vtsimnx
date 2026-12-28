#pragma once

#include "core/coupled_solver.h"

namespace coupled_solver::test {
// Exercises the complete assembled residual, including eliminated water and
// wall rows. Numerical differences are confined to the C++ test build.
void checkReducedJacobian(VentilationNetwork& vent, ThermalNetwork& thermal,
                          const SimulationConstants& constants, bool duct = false,
                          bool limited = false, HumidityNetwork* humidity = nullptr);
// Verify one-sided sensitivity of an exactly stagnant pressure-driven branch.
void checkZeroFlowWaterJacobian(VentilationNetwork& vent, ThermalNetwork& thermal,
                                const SimulationConstants& constants, std::string_view kind, double flow);
}
