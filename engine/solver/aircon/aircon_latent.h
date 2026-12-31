#pragma once

#include "aircon/aircon_controller.h"
#include "aircon/aircon_saturation.h"
#include <limits>

namespace aircon::latent {

// Temperature-priority supply X for Qs = m cp (Tin - Tout).
struct CoilPartials {
    double dInT=0., dOutT=0., dInX=1., dMass=0.;
};

// Derivatives of the physical surface temperature at fixed dry-air mass.
struct SurfacePartials {
    double dInT=0., dOutT=1., dInX=0., dMass=0.;
};

struct LatentProcessResult {
    const char* regime = "unclassified"; // diagnostic branch, not a control state
    double sensibleHeatCapacity = 0.0; // [W]
    double latentHeatCapacity = 0.0;   // [W]
    double reheatCapacity = 0.0;       // [W], separate from cooling-coil load
    bool humidityCapacityLimited = false;
    double supplyX = 0.0;              // [kg/kg(DA)]
    // 除湿量 [kg/s]（正=凝縮で空気から除去）。mDot*(xIn-xSupply)+
    double condensationRateKgPerS = 0.0;
    double coilTemp = 0.0;             // [degC]
    SurfacePartials surfacePartials{}; // populated when supply derivatives are requested
    double coilX = 0.0;                // [kg/kg(DA)]
    double effectiveBypassFactor = 0.0; // operating-flow value, for coil diagnostics
    double supplyRhPercent = 0.0;      // [%]
    double supplyXUpperBound = std::numeric_limits<double>::infinity(); // conservative boundary target, including outlet/f32 guards
    double unboundedSupplyRhPercent = 0.0;
    bool saturationLimited = false;
};

double totalHeatCapacity(const LatentProcessResult& loads);

bool usesPhysicalCoil(const VertexProperties& node);
double effectiveBypassFactor(const VertexProperties& node, double actualFlowM3s);

bool settledDryFanTrial(const VertexProperties& unit, const AirconValidationData& data,
                        const LatentProcessResult& loads, bool fanTrialDone);

double coolingCapacityAtFloor(const AirconValidationData& data,
    const VertexProperties& node, double flow, bool moist);
double minimumCoolingOutletTemperature(const AirconValidationData& data,
    const VertexProperties& node, double flow, bool moist);
double humidityRequestedOutletTemperature(const AirconValidationData& data,
    const VertexProperties& node, double flow, bool moist);

// 室外機風量 [m³/s]。ac_spec.V_outer.<mode>.rtd があればそれを使い、無ければ従来の 25.5 m³/min。
double outerFlowRateM3s(const nlohmann::json& acSpec, const char* modeKey);

acmodel::InputData buildAcmodelInput(const AirconValidationData& validData,
                                     double sensibleHeatCapacity,
                                     double latentHeatCapacity,
                                     double airFlowRate,
                                     const char* modeKey = "cooling",
                                     const nlohmann::json* acSpec = nullptr);

// Cooling: sensible temperature first, then one saturation constraint for all methods.
// Temperature priority uses latent_method; pre_rh never overrides the cooling process.
// Active room humidity control requires humidity_priority or temperature_humidity.
// No humidification: xSupply <= xIn. Latent heat and condensate use final xSupply.
LatentProcessResult estimateLatentProcess(const AirconValidationData& validData,
                                          OperationMode operationMode,
                                          double sensibleHeatCapacity,
                                          double airFlowRate,
                                          const VertexProperties& nodeProps,
                                          bool moistEnthalpyEnabled = false,
                                          CoilPartials* partials = nullptr);

// Forward coil and optional supply-X derivatives at the same dry-air mass flow [kg/s].
LatentProcessResult evaluateCoolingCoil(
        const VertexProperties& node, double inlet, double outlet,
        double x, double mass, bool enthalpy=true, CoilPartials* partials=nullptr);

// Shared boundary acceptance: requested tolerance capped at 1e-7 kg/kg(DA),
// plus a hard saturation bound independent of the iterate tolerance.
bool supplyHumidityNeedsUpdate(const VertexProperties& node,
                                const LatentProcessResult& loads,
                                double humidityAbsTol);

// 吹出湿度・除湿量を空調ノードへ反映（湿気移流境界と診断の正本）。
// 固定境界を変更した場合は必ず再計算。許容内なら解いた境界値を保持する。
bool applySupplyHumidityToAirconNode(ThermalNetwork& thermalNetwork,
                                     const std::string& airconKey,
                                     const LatentProcessResult& loads,
                                     double humidityAbsTol = aircon::tol::kSupplyX,
                                     double relaxation = 0.5,
                                     bool coupledEnthalpy = false,
                                     bool contracting = false);

// OFF（または送風のみ）: 除湿量を 0 にする。湿度は室と同時に求解する。
// 固定境界から未知数へ変わる場合 true（外側ループ再計算要求用）。
bool applyPassthroughHumidityToAirconNode(ThermalNetwork& thermalNetwork,
                                          const std::string& airconKey,
                                          double humidityAbsTol = aircon::tol::kSupplyX);

} // namespace aircon::latent

