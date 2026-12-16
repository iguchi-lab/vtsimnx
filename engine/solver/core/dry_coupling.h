#pragma once

#include "network/ventilation_network.h"
#include "network/thermal_network.h"

namespace beta_coupling {

enum class Method { Picard, Anderson, Newton, DirectNewton };

struct Flow {
    double volume; // m3/s
    double mass;   // kg/s, signed in branch direction
    double dp;     // derivative of mass wrt source minus target pressure [kg/(s Pa)]
    double ts;     // derivatives including buoyancy [kg/(s K)]
    double tt;
};

Flow branchFlow(const EdgeProperties& edge, double ps, double pt, double ts, double tt);

struct Result {
    bool accepted = false;
    int iterations = 0;
    int evaluations = 0;
    int pressures = 0;
    int temperatures = 0; // retained after elimination
    int walls = 0;
    bool reusedWallFactor = false;
    double fullHeatResidual = 0.0;
    int accelerated = 0;
    double massResidual = 0.0;
    double heatResidual = 0.0;
};

// Only the ventilation starting values are changed, and only after convergence.
// Fixed temperature boundaries and the thermal time history remain untouched.
Result predict(VentilationNetwork& vent, ThermalNetwork& thermal,
               const SimulationConstants& constants, Method method);
// Returns true only for a complete direct solution. Other methods just seed the solver.
bool tryPrediction(VentilationNetwork& vent, ThermalNetwork& thermal,
                   const SimulationConstants& constants, std::ostream& logs);

} // namespace beta_coupling
