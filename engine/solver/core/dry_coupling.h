#pragma once

#include <optional>
#include <string_view>
#include "network/ventilation_network.h"
#include "network/thermal_network.h"

class HumidityNetwork;

namespace beta_coupling {

inline constexpr int kReducedUnknownLimit = 64;

enum class Method { Newton, DirectNewton, CoupledNewton };

// Interpret legacy setting names once at the solver boundary.
struct TrialMode {
    std::string_view name;
    explicit TrialMode(const char* raw = nullptr) : name(raw ? raw : "") {}
    bool automatic() const { return name == "auto_hvac"; }
    bool moist() const { return name == "newton_moist_coupled"; }
    bool coupled() const { return automatic() || moist() || name == "newton_hvac"; }
    bool useNewton(bool selected) const { return coupled() && (!automatic() || selected); }
    bool retriesBoundary(std::string_view change, bool selected) const {
        // Updated coil humidity can change total capacity even at fixed T and flow.
        // The PT capacity search owns its bracket until it settles.
        return !change.empty() && (moist() || (automatic() && selected && change != "capacity"));
    }
    std::optional<Method> method() const;
};

struct Flow {
    double volume; // m3/s
    double mass;   // kg/s, signed in branch direction
    double dp;     // derivative of mass wrt source minus target pressure [kg/(s Pa)]
    double ts;     // derivatives including buoyancy [kg/(s K)]
    double tt;
    double xs = 0.; // derivative of dry-air mass wrt source humidity ratio [kg/s per kg/kgDA]
    double xt = 0.;
    double speed = 0.; // derivative of mass flow wrt active fan speed ratio
    double ratio = 1.; // dry-air density used for advection, relative to reference

    bool hasDerivative() const {
        return dp!=0. || ts!=0. || tt!=0. || xs!=0. || xt!=0. || speed!=0.;
    }
};

// Positive fanSpeed evaluates a trial from the rated curve without mutation.
// The default uses the edge's current curve, including a stopped fan.
Flow branchFlow(const EdgeProperties& edge, double ps, double pt, double ts, double tt,
                double xs = 0., double xt = 0., double fanSpeed = 0.);

// PT fan command at fixed humidity. Pressure is the source minus target
// pressure; speed is the running fan ratio. This is not the total coil duty.
struct VolumeDuty {
    double watts, dPressure, dSpeed, dInletT, dOutletT;
};
VolumeDuty volumeSensibleDuty(const Flow& flow, const EdgeProperties& fan,
                              double inlet, double outlet, double inletX, double outletX);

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

// Warm starts only seed ventilation. DirectNewton and CoupledNewton also commit thermal unknowns
// and transport on success. Fixed boundaries and previous-step nodes stay fixed.
Result predict(VentilationNetwork& vent, ThermalNetwork& thermal,
               const SimulationConstants& constants, Method method);
bool supportsWaterElimination(const SimulationConstants& constants);
bool eligibleMoistState(const ThermalNetwork& thermal, bool refreshDuctLimit = false);

// Numerical policy only: small passive networks or eligible temperature-controlled HVAC.
// Explicit settings (including 0) take precedence. Do not infer equipment laws here.
const char* selectedMode(const VentilationNetwork& vent, const ThermalNetwork& thermal,
                         const SimulationConstants& constants);

// Returns true only for a complete direct solution. Other methods just seed the solver.
bool tryPrediction(VentilationNetwork& vent, ThermalNetwork& thermal,
                   const SimulationConstants& constants, std::ostream& logs, TrialMode mode,
                   const char** rejection = nullptr, bool solveDuct = false,
                   bool* refreshLimit = nullptr, HumidityNetwork* humidity = nullptr,
                   const std::vector<double>* appliedPhaseHeat = nullptr, bool* controlOnly = nullptr);

} // namespace beta_coupling
