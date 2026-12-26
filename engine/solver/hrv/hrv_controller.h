#pragma once

#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "types/common_types.h"

#include <ostream>
#include <string>
#include <vector>

#include <unordered_map>

struct HumidityNetworkTerms;

namespace hrv {

void addDryHumidityRows(const Graph& graph, const VentilationNetwork& vent,
                        const std::unordered_map<std::string, Vertex>& keys,
                        HumidityNetworkTerms& terms);

// Shared by the sequential boundary update and the coupled temperature equations.
struct HrvParams {
    double eta_t = 0.0;
    double eta_x = 0.0;
    std::string recovery = "sensible";
    std::string exhaust_node;
    std::string exhaust_out;
};
HrvParams readParams(const VertexProperties& node);

// Flow-weighted effectiveness. The derivative is with respect to signed
// incoming mass flows; no exchange takes place if either stream is stopped
// or reversed. Both branches use this same piecewise relation.
struct Fraction {
    double value = 0., dOwn = 0., dOther = 0.;
};
inline Fraction recoveryFraction(double own, double other, double eta) {
    if (!(own > 0. && other > 0.)) return {};
    if (other >= own) return {eta, 0., 0.};
    return {eta * other / own, -(eta * other / own) / own, eta / own};
}

// Both temperature and humidity obey this same linear mixing law once
// the two signed stream masses are fixed. Derivatives are useful for
// the coupled residual; choose the reverse inlet before calling.
struct Blend {
    double value, dInlet, dOther, dOwnMass, dOtherMass;
};
inline Blend recoveryBlend(double inlet, double other, const Fraction& f) {
    const double difference = other - inlet;
    return {inlet + f.value * difference, 1. - f.value, f.value,
            f.dOwn * difference, f.dOther * difference};
}

struct AirState { double t, x; };

// Adiabatic equilibrium after the dry exchange law. Condensate is drained
// immediately; the equivalent liquid mass is per kg dry air. No frost model.
struct LiquidEquilibrium {
    AirState air;
    double liquid = 0.;
    bool unsupportedFrozen = false;
};
LiquidEquilibrium equilibrateLiquid(AirState inlet);

// Local energy row for the nonfrozen liquid branch. The drain is eliminated
// as dry.x - outlet.x; the caller must enforce phase feasibility separately.
// Residual is J/kg dry air, derivatives are with respect to T and X of each
// independent state (no saturation chain rule is included here).
struct LiquidEnergyRow {
    double residual;
    AirState dDry, dOutlet;
};
LiquidEnergyRow liquidEnergyRow(AirState dry, AirState outlet);

// Exhaust temperature from opposing total enthalpy transfer. The
// supply temperature and exhaust humidity are independent arguments;
// their own mixing rows/chain rule supply the remaining derivatives.
// Only called when both streams are forward, so fractions are bounded.
struct MoistExhaust {
    double temperature;
    AirState dOutdoor, dReturn;
    double dSupplyT, dExhaustX, dOwnMass, dOtherMass;
};
MoistExhaust moistExhaustTemperature(AirState outdoor, AirState room,
    double supplyT, double exhaustX, const Fraction& te, const Fraction& xe);

// Forward dry-exchange outlet plus analytic partials. The mass arguments
// are independently signed supply/exhaust dry-air mass rates; use only
// when both are positive. Condensation is applied after these two states.
struct DryOutletRow {
    AirState state;
    AirState dOutdoorT, dOutdoorX, dReturnT, dReturnX, dSupplyMass, dExhaustMass;
};
struct DryRecoveryRows { DryOutletRow supply, exhaust; };
DryRecoveryRows dryRecoveryRows(AirState outdoor, AirState room,
                                double ms, double me, double etaT, double etaX);

// Shared four-port forward-flow boundary for the sequential update and
// future condensed PTX rows. The exhaust exchange must be calculated with
// the *dry-exchange* supply temperature and exhaust humidity, before the
// two adiabatic liquid equilibria alter either outlet.
struct MoistRecoveryEquilibrium {
    LiquidEquilibrium supply, exhaust;
};
MoistRecoveryEquilibrium equilibrateMoistRecovery(AirState outdoor, AirState room,
    AirState drySupply, AirState dryExhaust, const Fraction& te, const Fraction& xe);

struct BoundaryError {
    double temperature = 0., humidity = 0.;
};
// Compare/update the boundaries using accepted signed branch mass flow.
// A comparison does not mutate either graph.
void updateSupplyBoundaries(ThermalNetwork& thermalNetwork,
                                     const VentilationNetwork& ventilation,
                                     bool moistEnthalpy,
                                     std::ostream& logs,
                                     int logVerbosity,
                                     bool updateTemperature = true,
                                     bool updateHumidity = true);
BoundaryError boundaryError(const ThermalNetwork& thermalNetwork,
                            const VentilationNetwork& ventilation,
                            bool moistEnthalpy, std::ostream* diagnostics = nullptr);
bool hasRecovery(const ThermalNetwork& thermalNetwork);

const std::vector<std::string>& orderedKeys(const ThermalNetwork& thermalNetwork);
std::vector<double> collectSensibleRecoveredW(ThermalNetwork& thermalNetwork,
                                              const VentilationNetwork& ventilation);
std::vector<double> collectLatentRecoveredW(ThermalNetwork& thermalNetwork,
                                            const VentilationNetwork& ventilation);

} // namespace hrv
