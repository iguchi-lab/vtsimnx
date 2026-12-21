#pragma once

#include "network/ventilation_network.h"
#include "network/thermal_network.h"

class HumidityNetwork;

namespace beta_coupling {

inline constexpr int kPassiveMoistUnknownLimit = 64;

enum class Method { Newton, DirectNewton, HvacNewton, MoistReducedNewton };

struct Flow {
    double volume; // m3/s
    double mass;   // kg/s, signed in branch direction
    double dp;     // derivative of mass wrt source minus target pressure [kg/(s Pa)]
    double ts;     // derivatives including buoyancy [kg/(s K)]
    double tt;
    double xs = 0.; // derivative of dry-air mass wrt source humidity ratio [kg/s per kg/kgDA]
    double xt = 0.;
};

Flow branchFlow(const EdgeProperties& edge, double ps, double pt, double ts, double tt,
                double xs = 0., double xt = 0.);

struct Result {
    bool accepted = false;
    bool ductHeatingLimited = false;
    bool ductCoolingLimited = false;
    const char* rejection = nullptr;
    int iterations = 0;
    int evaluations = 0;
    int setpoints = 0, recoveryRows = 0, wetRecoveryRows = 0;
    int pressures = 0;
    int humidities = 0; // eliminated linear water rows, if any
    int temperatures = 0; // retained after elimination
    int walls = 0;
    bool reusedWallFactor = false;
    bool reusedAssembly = false;
    double fullHeatResidual = 0.0;
    double massResidual = 0.0;
    double heatResidual = 0.0;
};

// Warm starts only seed ventilation. DirectNewton and HvacNewton also commits thermal unknowns
// and transport on success. Fixed boundaries and previous-step nodes stay fixed.
Result predict(VentilationNetwork& vent, ThermalNetwork& thermal,
               const SimulationConstants& constants, Method method);
// Shared topology guard for passive moist trials (also used by the direct test entry).
bool reducedMoistTopology(const ThermalNetwork& thermal);
// First nonlinear-density PTX subset: passive, positive-inventory water rows.
bool reducedMoistDensityTopology(const ThermalNetwork& thermal);

// Numerical policy only: small passive networks or eligible temperature-controlled HVAC.
// Explicit settings (including 0) take precedence. Do not infer equipment laws here.
const char* selectedMode(const VentilationNetwork& vent, const ThermalNetwork& thermal,
                         const SimulationConstants& constants);

// Returns true only for a complete direct solution. Other methods just seed the solver.
bool tryPrediction(VentilationNetwork& vent, ThermalNetwork& thermal,
                   const SimulationConstants& constants, std::ostream& logs,
                   const char** rejection = nullptr, bool solveDuct = false,
                   bool* refreshLimit = nullptr, HumidityNetwork* humidity = nullptr,
                   const std::vector<double>* appliedPhaseHeat = nullptr);

} // namespace beta_coupling
