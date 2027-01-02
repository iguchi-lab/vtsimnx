#include "network/humidity_network.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_capacity.h"
#include "aircon/aircon_tolerances.h"

#include "aircon/aircon_network_utils.h"
#include "aircon/aircon_humidity_control.h"
#include "aircon/aircon_operation_mode.h"
#include "archenv/include/archenv.h"
#include "core/thermal/thermal_moist_air.h"
#include "aircon/coil_transfer.h"
#include "network/thermal_network.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace {
constexpr double kAirDensity = archenv::DENSITY_DRY_AIR;         // [kg/m^3]
constexpr double kAirSpecificHeat = archenv::SPECIFIC_HEAT_AIR;   // [J/(kg·K)]
constexpr double kDefaultOuterFlowRate = 25.5 / 60.0;             // m^3/s
constexpr double kDefaultBypassFactor = 0.1;                      // [-]
constexpr double kDefaultSupplyRhPercent = 95.0;                  // [%]
constexpr double kDefaultCoilFaceArea = 0.133;                    // [m^2]
constexpr double kDefaultCoilSurfaceArea = 4.84;                  // [m^2]

inline std::optional<double> readFinitePositiveSpecNumber(const nlohmann::json& spec, const char* key) {
    if (!spec.is_object() || !spec.contains(key) || !spec[key].is_number()) return std::nullopt;
    const double v = spec[key].get<double>();
    if (!std::isfinite(v) || !(v > 0.0)) return std::nullopt;
    return v;
}

inline double readBypassFactor(const VertexProperties& nodeProps) {
    const auto& spec = nodeProps.ac_spec;
    auto read = [&](const char* key, double& out) -> bool {
        if (!spec.is_object() || !spec.contains(key) || !spec[key].is_number()) return false;
        out = spec[key].get<double>();
        return std::isfinite(out);
    };
    double bf = kDefaultBypassFactor;
    if (!read("bf", bf) && !read("BF", bf) && !read("bypass_factor", bf)) {
        return kDefaultBypassFactor;
    }
    return std::clamp(bf, 0.0, 0.99);
}

enum class CoilLaw { Passthrough, Saturation, Rh95, Bypass, Aoaf, Reheat };

// A missing method follows the controller's default. Preserve the legacy
// RH95 fallback for an explicit but unrecognized method.
CoilLaw selectedCoil(const VertexProperties& node, AirconControlMode mode) {
    const auto& spec = node.ac_spec;
    const auto entry = spec.find("latent_method");
    if (entry == spec.end() || !entry->is_string())
        return mode == AirconControlMode::TemperaturePriority ? CoilLaw::Rh95 : CoilLaw::Saturation;
    const auto name = toLowerCopy(entry->get<std::string>());
    if (name == "bf") return CoilLaw::Bypass;
    if (name == "coil_aoaf" || name == "aoaf" || name == "literature") return CoilLaw::Aoaf;
    if (name == "none" || name == "rh100" || name == "ideal_coil") return CoilLaw::Saturation;
    return CoilLaw::Rh95;
}

bool physicalCoil(CoilLaw law) {
    return law == CoilLaw::Bypass || law == CoilLaw::Aoaf;
}

inline double readCoilFaceArea(const VertexProperties& nodeProps) {
    const auto& spec = nodeProps.ac_spec;
    if (auto v = readFinitePositiveSpecNumber(spec, "Af")) return *v;
    if (auto v = readFinitePositiveSpecNumber(spec, "coil_face_area")) return *v;
    return kDefaultCoilFaceArea;
}

inline double readCoilSurfaceArea(const VertexProperties& nodeProps) {
    const auto& spec = nodeProps.ac_spec;
    if (auto v = readFinitePositiveSpecNumber(spec, "Ao")) return *v;
    if (auto v = readFinitePositiveSpecNumber(spec, "coil_surface_area")) return *v;
    return kDefaultCoilSurfaceArea;
}

inline std::optional<double> referenceFlow(const VertexProperties& node) {
    if (auto v = readFinitePositiveSpecNumber(node.ac_spec, "bf_reference_flow_rate")) return v;
    const auto& spec = node.ac_spec;
    if (spec.is_object() && spec.contains("V_inner") && spec["V_inner"].is_object() &&
        spec["V_inner"].contains("cooling"))
        return readFinitePositiveSpecNumber(spec["V_inner"]["cooling"], "rtd");
    return std::nullopt;
}

} // namespace

namespace aircon::latent {

LatentProcessResult evaluateCoolingCoil(
        const VertexProperties& node, double inlet, double outlet,
        double x, double mass, bool enthalpy, CoilPartials* partials, double supplyLimit) {
    AirconValidationData data{};
    data.additionalSupplyXUpperBound = supplyLimit;
    data.indoorTemp = inlet;
    data.airconTemp = outlet;
    data.indoorX = x;
    data.setTemp = node.current_pre_temp;
    // Same sensible input to the forward coil as calculateHeatCapacity.
    const double sensible = mass * archenv::SPECIFIC_HEAT_AIR * std::max(0.,inlet-outlet);
    return estimateLatentProcess(data,OperationMode::Cooling,sensible,
                        mass/archenv::DENSITY_DRY_AIR,node,enthalpy,partials);
}

bool usesPhysicalCoil(const VertexProperties& node) {
    return physicalCoil(selectedCoil(node, node.control_mode));
}

namespace {
struct Bypass {
    double factor;
    double dMass = 0.;
};

Bypass bypassAtFlow(const VertexProperties& node, double flow, bool differentiate) {
    const double bf = readBypassFactor(node);
    if (!(flow > 0.) || bf == 0.) return {0.};
    if (node.ac_spec.is_object() && !node.ac_spec.value("bf_flow_correction", true)) return {bf};
    const auto reference = referenceFlow(node);
    if (!reference) return {bf};
    const double value = std::exp(std::log(bf) * *reference / flow);
    return {value, differentiate && value > 0. ? -value * std::log(value) / (kAirDensity * flow) : 0.};
}
} // namespace

double effectiveBypassFactor(const VertexProperties& node, double actualFlowM3s) {
    return bypassAtFlow(node, actualFlowM3s, false).factor;
}

double totalHeatCapacity(const LatentProcessResult& loads) {
    return std::max(0.0, loads.sensibleHeatCapacity) + std::max(0.0, loads.latentHeatCapacity);
}

double outerFlowRateM3s(const nlohmann::json& acSpec, const char* modeKey) {
    // 係数同定は V_outer.<mode>.rtd を使う。電力推定の運転点も同じ機種値を優先する（#144）。
    // 回路網の室内機実風量（V_inner / aircon.vol）とは別物。
    if (acSpec.is_object() && acSpec.contains("V_outer") && acSpec["V_outer"].is_object() &&
        modeKey != nullptr && acSpec["V_outer"].contains(modeKey) &&
        acSpec["V_outer"][modeKey].is_object()) {
        if (auto v = readFinitePositiveSpecNumber(acSpec["V_outer"][modeKey], "rtd")) {
            return *v;
        }
    }
    return kDefaultOuterFlowRate;
}

acmodel::InputData buildAcmodelInput(const AirconValidationData& validData,
                                     double sensibleHeatCapacity,
                                     double latentHeatCapacity,
                                     double airFlowRate,
                                     const char* modeKey,
                                     const nlohmann::json* acSpec) {
    acmodel::InputData input;
    input.T_ex = validData.outdoorTemp;
    input.T_in = validData.indoorTemp;
    input.X_ex = validData.outdoorX;
    input.X_in = validData.indoorX;
    input.Q_S = sensibleHeatCapacity;
    input.Q_L = latentHeatCapacity;
    input.Q = sensibleHeatCapacity + latentHeatCapacity;
    input.V_inner = airFlowRate;
    input.V_outer =
        (acSpec != nullptr) ? outerFlowRateM3s(*acSpec, modeKey) : kDefaultOuterFlowRate;
    input.V_vent = 0.0; // 未入力時は各モデル側の既定値を使用
    return input;
}

namespace {
void applyAoafCoil(const VertexProperties& nodeProps, double tIn, double tOut, double xIn,
                    double airFlowRate, LatentProcessResult& result, CoilPartials* partials) {
    const double flow = std::abs(airFlowRate);
    const double kx = coolingCoilMassTransferCoefficient(flow, readCoilFaceArea(nodeProps));
    const double hs = result.sensibleHeatCapacity;
    const double te = tIn - hs / (kAirSpecificHeat * kAirDensity * flow);
    // Report 4.2.1 steps 4-8; retain the current coupled inlet state.
    // Boundary-only regularization authorized for current-time coupling:
    // a hypothetical outlet must not be wetter than the inlet. In the
    // fully wet domain Xsat(Te) <= Xr the report equation is unchanged.
    const double xe = std::min(xIn, archenv::absolute_humidity(std::max(-80.0, te), 100.0));
    const double ts = 0.5 * (tIn + te), xs = 0.5 * (xIn + xe);
    const double alpha = kx * (kAirSpecificHeat + archenv::SPECIFIC_HEAT_WATER_VAPOR * xs);
    result.regime = "coil_dry_or_inactive";
    if (alpha > 0.0 && hs > 0.0) {
        result.coilTemp = ts - hs / (alpha * readCoilSurfaceArea(nodeProps));
        result.coilX = archenv::absolute_humidity(std::max(-80.0, result.coilTemp), 100.0);
        const double m = kAirDensity*flow, drop = ts-result.coilTemp;
        const double cp = archenv::SPECIFIC_HEAT_WATER_VAPOR;
        const double deOut = xe < xIn && te > -80. ?
            archenv::absolute_humidity_slope(te,100.) : 0.;
        const auto surface = [&](double di, double dout, double dx, double dm, double de) {
            const double ds = .5*(dx+de);
            const double dkOverK = kTransferLogSlope*dm/(m*kx);
            return .5*(di+dout) - drop*(dm/m + (di-dout)/(tIn-tOut)
                - dkOverK - kx*cp*ds/alpha);
        };
        if (partials)
            result.surfacePartials = {surface(1,0,0,0,0), surface(0,1,0,0,deOut),
                                      surface(0,0,1,0,xe == xIn), surface(0,0,0,1,0)};
        if (aircon::humidity_control::dewPoint(xIn) > result.coilTemp) {
            const double hr = std::max(0.0, archenv::vapor_enthalpy(result.coilTemp) *
                kx * (xs-result.coilX) * readCoilSurfaceArea(nodeProps));
            // Report watts become water removal using the common energy ledger.
            result.supplyX = xIn - hr / (archenv::vapor_latent_heat(tOut) * kAirDensity * flow);
            result.regime = "coil_wet";
            if (partials && hr > 0.) {
                const double L = archenv::vapor_latent_heat(tOut);
                const double H = archenv::vapor_enthalpy(result.coilTemp);
                const double sat = result.coilTemp > -80. ?
                    archenv::absolute_humidity_slope(result.coilTemp,100.) : 0.;
                const double removal = hr/(m*L);
                auto derivative = [&](double dout, double dx, double dm, double de, double dc) {
                    const double ds = .5*(dx+de);
                    const double dkOverK = kTransferLogSlope*dm/(m*kx);
                    return dx - removal*(cp*dc/H + dkOverK + (ds-sat*dc)/(xs-result.coilX)
                        + archenv::LATENT_HEAT_VAPORIZATION_T_COEFF*dout/L - dm/m);
                };
                const auto& d=result.surfacePartials;
                *partials = {derivative(0,0,0,0,d.dInT), derivative(1,0,0,deOut,d.dOutT),
                             derivative(0,1,0,xe == xIn,d.dInX), derivative(0,0,1,0,d.dMass)};
            }
        }
    }
}

void applyBypassCoil(const VertexProperties& nodeProps, double tIn, double tOut, double xIn,
                    double airFlowRate, LatentProcessResult& result, CoilPartials* partials) {
    const double flow = std::abs(airFlowRate);
    const auto bypass = bypassAtFlow(nodeProps, flow, partials != nullptr);
    result.effectiveBypassFactor = bypass.factor;
    const double contact = 1.0 - result.effectiveBypassFactor;
    // Integrate heat and water transfer through ONE uniform-temperature
    // surface. Lewis relation gives the same contact effectiveness for T
    // and x; no guessed outlet humidity or arithmetic-mean overshoot.
    const double effectiveness = std::max(contact, 1e-12);
    result.coilTemp = tIn - (tIn-tOut) / effectiveness;
    // Capacity trials can request physically unreachable coil temperatures.
    // Keep psychrometrics finite; the shared coil-floor search bounds the
    // accepted solution, rather than hiding the infeasible temperature.
    result.coilX = std::max(0.0, archenv::absolute_humidity(
        std::max(-80.0, result.coilTemp), 100.0));
    result.supplyX = std::min(xIn, xIn + contact * (result.coilX-xIn));
    if (partials) {
        const double dTemp = contact > 1e-12 ? -(tIn-tOut)*bypass.dMass/(contact*contact) : 0.;
        result.surfacePartials = {1.-1./effectiveness,1./effectiveness,0.,dTemp};
    }
    if (partials && result.coilX < xIn) {
        const double bf = result.effectiveBypassFactor;
        const double db = bypass.dMass;
        const double slope = result.coilTemp > -80. ?
            archenv::absolute_humidity_slope(result.coilTemp,100.) : 0.;
        const auto& d = result.surfacePartials;
        *partials = {contact*slope*d.dInT,contact*slope*d.dOutT,
                     bf,db*(xIn-result.coilX)+contact*slope*d.dMass};
    }
    result.regime = "bypass_factor";
}

} // namespace

namespace {
void setCoolingEnthalpyLoads(LatentProcessResult& result, double tIn, double tOut,
                            double xIn, double airFlowRate) {
    const double qTotal = thermal_moist_air::processedEnthalpyHeatW(
        tIn, xIn, tOut, result.supplyX, airFlowRate, /*heating=*/false);
    const double sensible = -thermal_moist_air::signedSensibleHeatW(
        tIn, xIn, tOut, result.supplyX, std::abs(airFlowRate), true);
    // The dry-coil branch has already established exactly equal humidity.
    // Its enthalpy drop is entirely sensible; do not manufacture latent
    // duty by subtracting two algebraically equal floating-point values.
    result.sensibleHeatCapacity = result.condensationRateKgPerS == 0.0
        ? qTotal : std::clamp(sensible, 0.0, qTotal);
    result.latentHeatCapacity = std::max(0.0, qTotal - result.sensibleHeatCapacity);
}

void finishMoisture(LatentProcessResult& result, double tOut, double xIn,
                    double airFlowRate, CoilPartials* partials) {
    auto rhPercent = [&](double x) {
        return aircon::humidity_control::relativeHumidityPercent(tOut, x);
    };
    result.unboundedSupplyRhPercent = rhPercent(std::max(0.0, result.supplyX));
    result.saturationLimited = result.supplyX > result.supplyXUpperBound;
    result.supplyX = std::clamp(result.supplyX, 0.0, std::min(xIn, result.supplyXUpperBound));
    // 丸めで吸込よりわずかに乾いた吹出（除湿量 ~1e-13 kg/s）を乾きコイルとして扱う。
    // 微小な正の除湿量が残ると吹出湿度が固定境界のままになり、
    // 吹出=吸込の関係を外側反復で1回ずつ追うことになって収束が極端に遅くなる。
    if (xIn - result.supplyX <= aircon::tol::kDryCoilX) {
        result.supplyX = xIn;
        if (partials) *partials = {};
    } else if (partials && result.supplyX <= 0.) {
        *partials = {0.,0.,0.,0.};
    } else if (partials && result.saturationLimited) {
        const double slope = result.supplyXUpperBound < saturationHumidityUpperBound(tOut)
            ? 0. : saturationHumidityUpperBoundSlope(tOut);
        *partials = {0.,slope,0.,0.};
    }
    result.supplyRhPercent = rhPercent(result.supplyX);
    result.condensationRateKgPerS = kAirDensity * std::abs(airFlowRate) * (xIn - result.supplyX);
}

// On infeasible combined demand, give temperature priority and keep
// the RH deficit visible. If even the warm endpoint exceeds capacity,
// the ordinary temperature search handles it.
template<class Evaluate>
void limitReheatDuty(LatentProcessResult& result, double limit, double xIn, Evaluate evaluate) {
    double lo = result.supplyX, hi = std::min(xIn, result.supplyXUpperBound);
    double fLo = totalHeatCapacity(result) - limit;
    evaluate(hi);
    double fHi = totalHeatCapacity(result) - limit;
    if (!(fHi <= 0.)) return;
    // 全熱は吹出湿度について単調なので、挟み込みを保つ Illinois 法で
    // 能力上限の吹出湿度を求める（二分法 50 回の代わり。数回で収束する）。
    // 解は常に能力以内の側（hi）を採る。
    // This root feeds the condensate Newton residual (kg/s). A coarse
    // equipment tolerance makes the returned supply humidity jump between
    // neighboring iterates. Resolve the bracket to roundoff on each scale.
    constexpr double relative = 32. * std::numeric_limits<double>::epsilon();
    const double xTol = std::min(1e-12, relative * std::abs(hi));
    const double fTol = relative * std::max(1.0, std::abs(limit));
    int side = 0;
    double fHiTrue = fHi;  // Illinois の重み付け前の f(hi)
    for (int i = 0; i < 60 && hi - lo > xTol && -fHiTrue > fTol; ++i) {
        double mid = (lo * fHi - hi * fLo) / (fHi - fLo);
        if (!(mid > lo && mid < hi)) mid = 0.5 * (lo + hi);
        evaluate(mid);
        const double fMid = totalHeatCapacity(result) - limit;
        if (fMid > 0.0) {
            lo = mid; fLo = fMid;
            if (side == -1) fHi *= 0.5;
            side = -1;
        } else {
            hi = mid; fHi = fMid; fHiTrue = fMid;
            if (side == +1) fLo *= 0.5;
            side = +1;
        }
    }
    evaluate(hi);
    result.humidityCapacityLimited = true;
}

// At an interior reheat-capacity root, differentiate the same gross
// cooling duty used by the scalar search. Reheat is not part of the
// cooling rating, even when the supply is warmer than the return.
void linearizeLimitedReheat(const LatentProcessResult& result, double ti, double to,
                            double xi, double mass, bool moist, CoilPartials& d) {
    const double xo=result.supplyX, tc=result.coilTemp;
    if (!result.humidityCapacityLimited || !(xo>0.) ||
        xi-xo<=aircon::tol::kDryCoilX || xo>=result.supplyXUpperBound) return;
    const bool dew=tc<std::min(ti,to);
    const double dcX=dew ? 1./saturationHumidityUpperBoundSlope(tc) : 0.;
    const double dcIn=!dew && ti<to ? 1. : 0.;
    const double dcOut=!dew && to<=ti ? 1. : 0.;
    const double cp=moist ? thermal_moist_air::moistAirCp(xi) : kAirSpecificHeat;
    const double dc=-mass*(moist ? thermal_moist_air::moistAirCp(xo) :
                  kAirSpecificHeat+(xi-xo)*archenv::LATENT_HEAT_VAPORIZATION_T_COEFF);
    const double latentIn=moist ? archenv::vapor_enthalpy(ti) : archenv::vapor_latent_heat(tc);
    const double latentOut=moist ? archenv::vapor_enthalpy(tc) : latentIn;
    const double slope=-mass*latentOut+dc*dcX;
    if (!(slope<0.) || !std::isfinite(slope)) return;
    d={-(mass*cp+dc*dcIn)/slope, -dc*dcOut/slope,
        -mass*latentIn/slope, -totalHeatCapacity(result)/(mass*slope)};
}

void evaluateReheat(LatentProcessResult& result, const AirconValidationData& data,
                    double airFlowRate, const VertexProperties& nodeProps,
                    bool moistEnthalpyEnabled, CoilPartials* partials) {
    const double tIn = data.indoorTemp;
    const double tOut = data.airconTemp;
    const double xIn = std::max(0.0, data.indoorX);
    const double request = std::isfinite(nodeProps.aircon_step.humidity_supply_request)
        ? nodeProps.aircon_step.humidity_supply_request : xIn;
    const double wetCoilFloor = saturationHumidityUpperBound(nodeProps.min_coil_temperature);
    result.regime = "room_humidistat_reheat";
    // Simultaneous temperature/RH control uses an ideal cooling coil and
    // explicit reheat. Humidity priority uses its selected coil below.
    const double desiredX = std::max(wetCoilFloor, request);
    auto evaluate = [&](double x) {
        result.supplyX = std::clamp(x, 0.0, std::min(xIn, result.supplyXUpperBound));
        if (partials) {
            // A fixed humidistat request has zero local derivative.
            // At a clamped outlet use its active bound; finish handles
            // the dry/passthrough and zero-humidity cases.
            const double slope = x>=result.supplyXUpperBound &&
                result.supplyXUpperBound<xIn &&
                result.supplyXUpperBound>=saturationHumidityUpperBound(tOut)
                ? saturationHumidityUpperBoundSlope(tOut) : 0.;
            *partials={0.,slope,0.,0.};
        }
        finishMoisture(result, tOut, xIn, airFlowRate, partials);
        result.coilTemp = tOut;
        if (result.supplyX < xIn - 1e-12)
            result.coilTemp = std::min(tOut, aircon::humidity_control::dewPoint(result.supplyX));
        result.coilX = result.supplyX;
        const double cp = moistEnthalpyEnabled
            ? thermal_moist_air::moistAirCp(result.supplyX) : kAirSpecificHeat;
        result.reheatCapacity =
            kAirDensity * std::abs(airFlowRate) * cp * std::max(0.0, tOut - result.coilTemp);
        // Also account for sensible heating after a dry/pass-through coil.
        if (result.coilTemp > tIn) {
            result.reheatCapacity += kAirDensity * std::abs(airFlowRate) * cp * (result.coilTemp - tIn);
            result.coilTemp = tIn;
        }
        result.sensibleHeatCapacity = kAirDensity * std::abs(airFlowRate) *
            (moistEnthalpyEnabled ? 0.5 * (thermal_moist_air::moistAirCp(xIn) + cp) : cp) *
            std::max(0.0, tIn - result.coilTemp);
        result.latentHeatCapacity = result.condensationRateKgPerS * archenv::vapor_latent_heat(result.coilTemp);
        if (moistEnthalpyEnabled) {
            const double total = thermal_moist_air::processedEnthalpyHeatW(
                tIn, xIn, result.coilTemp, result.supplyX, airFlowRate, false);
            result.sensibleHeatCapacity = std::min(total, result.sensibleHeatCapacity);
            result.latentHeatCapacity = std::max(0.0, total - result.sensibleHeatCapacity);
        }
    };
    evaluate(desiredX);
    const auto limit = aircon::capacity::resolveMaxHeatCapacity(nodeProps, OperationMode::Cooling);
    if (limit && totalHeatCapacity(result) > *limit)
        limitReheatDuty(result, *limit, xIn, evaluate);
    if (partials)
        linearizeLimitedReheat(result,tIn,tOut,xIn,kAirDensity*std::abs(airFlowRate),moistEnthalpyEnabled,*partials);
}

// RH95 is the target for wet discharge, not an independent latent-only
// cooling command. With no reheat the saturated cooling path bounds the
// water removal per temperature drop: its convex saturation curve gives
// at least as much removal as a single-surface contact/bypass mixture.
// This leaves RH95 unchanged for inlet RH <= 95% and makes the cooling
// law continuous at zero lift for any unsaturated inlet.
void applyRh95Coil(double tIn, double tOut, double xIn,
                   LatentProcessResult& result, CoilPartials* partials) {
    result.regime = "rh95";
    const double target = std::max(0.0, archenv::absolute_humidity(tOut,kDefaultSupplyRhPercent));
    const double sensibleBound = xIn - (archenv::absolute_humidity(tIn,100.) -
                                       archenv::absolute_humidity(tOut,100.));
    result.supplyX = std::min(xIn,std::max(target,sensibleBound));
    if (!partials || !(result.supplyX < xIn)) return;
    if (sensibleBound > target)
        *partials = {-archenv::absolute_humidity_slope(tIn,100.),
                      archenv::absolute_humidity_slope(tOut,100.),1.,0.};
    else
        *partials = {0.,archenv::absolute_humidity_slope(tOut,kDefaultSupplyRhPercent),0.,0.};
}

LatentProcessResult evaluateProcess(const AirconValidationData& validData, CoilLaw law,
                                    double sensibleHeatCapacity, double airFlowRate,
                                    const VertexProperties& nodeProps, bool moistEnthalpyEnabled,
                                    CoilPartials* partials) {
    if (partials) *partials = {};
    moistEnthalpyEnabled = moistEnthalpyEnabled || nodeProps.aircon_step.rac_enthalpy_load;
    LatentProcessResult result;
    result.sensibleHeatCapacity = std::max(0.0, sensibleHeatCapacity);
    result.supplyX = std::max(0.0, validData.indoorX);

    if (law == CoilLaw::Passthrough) {
        result.regime = "non_cooling_passthrough";
        if (moistEnthalpyEnabled && airFlowRate > std::numeric_limits<double>::epsilon()) {
            const double qTotal = thermal_moist_air::processedEnthalpyHeatW(
                validData.indoorTemp,
                std::max(0.0, validData.indoorX),
                validData.airconTemp,
                result.supplyX,
                airFlowRate,
                /*heating=*/true);
            result.sensibleHeatCapacity = qTotal;
            result.latentHeatCapacity = 0.0;
        }
        return result;
    }
    if (!(airFlowRate > std::numeric_limits<double>::epsilon())) {
        result.regime = "no_flow";
        return result;
    }

    const double tIn = validData.indoorTemp;
    const double tOut = validData.airconTemp;
    const double xIn = std::max(0.0, validData.indoorX);
    result.coilTemp = tOut;
    result.coilX = xIn;

    // All cooling models share the same physical outlet constraint. The
    // sensible solution fixes tOut; water removal is derived from the final x.
    // Leave a sub-ppm margin for float32 temperature/humidity artifact rounding.
    result.supplyXUpperBound = std::min(
        saturationHumidityUpperBound(tOut), validData.additionalSupplyXUpperBound);
    if (law == CoilLaw::Reheat) {
        evaluateReheat(result, validData, airFlowRate, nodeProps, moistEnthalpyEnabled, partials);
        return result;
    }

    // The same forward model serves normal operation, capacity floors
    // and humidity probes. Only the selected equation changes.
    if (!(tIn > tOut)) {
        result.regime = "no_temperature_drop";
    } else if (law == CoilLaw::Saturation) {
        result.regime = "saturation_only";
    } else if (law == CoilLaw::Bypass) {
        applyBypassCoil(nodeProps,tIn,tOut,xIn,airFlowRate,result,partials);
    } else if (law == CoilLaw::Aoaf) {
        applyAoafCoil(nodeProps,tIn,tOut,xIn,airFlowRate,result,partials);
    } else {
        applyRh95Coil(tIn,tOut,xIn,result,partials);
    }
    finishMoisture(result, tOut, xIn, airFlowRate, partials);
    result.latentHeatCapacity = result.condensationRateKgPerS * archenv::vapor_latent_heat(tOut);
    if (moistEnthalpyEnabled) setCoolingEnthalpyLoads(result, tIn, tOut, xIn, airFlowRate);
    return result;
}

// No reheat or downstream limit while probing a coil. The node and
// its schedules stay read-only and the law is resolved once per search.
auto coolingProbe(AirconValidationData data, const VertexProperties& node,
                  double flow, bool moist, CoilLaw law) {
    data.additionalSupplyXUpperBound = std::numeric_limits<double>::infinity();
    return [data, &node, flow, moist, law](double temperature) mutable {
        data.airconTemp = temperature;
        const double sensible = kAirDensity * flow * kAirSpecificHeat * std::max(0.0, data.indoorTemp-temperature);
        return evaluateProcess(data, law, sensible, flow, node, moist, nullptr);
    };
}
} // namespace

LatentProcessResult estimateLatentProcess(const AirconValidationData& validData,
                                          OperationMode operationMode,
                                          double sensibleHeatCapacity,
                                          double airFlowRate,
                                          const VertexProperties& nodeProps,
                                          bool moistEnthalpyEnabled,
                                          CoilPartials* partials) {
    const auto law = operationMode != OperationMode::Cooling ? CoilLaw::Passthrough
        : aircon::humidity_control::simultaneous(nodeProps) ? CoilLaw::Reheat
        : selectedCoil(nodeProps, nodeProps.control_mode);
    return evaluateProcess(validData, law, sensibleHeatCapacity, airFlowRate,
                           nodeProps, moistEnthalpyEnabled, partials);
}

double minimumCoolingOutletTemperature(const AirconValidationData& data,
        const VertexProperties& node, double flow, bool moist) {
    const auto law = selectedCoil(node, node.control_mode);
    if (aircon::humidity_control::simultaneous(node) || !physicalCoil(law))
        return node.min_coil_temperature;
    if (data.indoorTemp <= node.min_coil_temperature) return node.min_coil_temperature;
    if (law == CoilLaw::Bypass) {
        const double bf = effectiveBypassFactor(node, flow);
        return bf*data.indoorTemp + (1.0-bf)*node.min_coil_temperature;
    }
    if (!(coolingCoilMassTransferCoefficient(flow, readCoilFaceArea(node)) > 0.0))
        return data.indoorTemp;
    auto probe = coolingProbe(data, node, flow, moist, law);
    const auto feasible = [&](double t) { return probe(t).coilTemp >= node.min_coil_temperature; };
    if (feasible(node.min_coil_temperature)) return node.min_coil_temperature;
    return aircon::capacity::bisectFeasibleBoundary(
        data.indoorTemp, node.min_coil_temperature, feasible, 40, 0.);
}

double humidityRequestedOutletTemperature(const AirconValidationData& data,
        const VertexProperties& node, double flow, bool moist) {
    const auto law = selectedCoil(node, node.control_mode);
    if (law == CoilLaw::Saturation)
        return std::min(data.indoorTemp, std::max(node.min_coil_temperature,
            aircon::humidity_control::dewPoint(node.aircon_step.humidity_supply_request)));
    const double lo = minimumCoolingOutletTemperature(data, node, flow, moist);
    auto probe = coolingProbe(data, node, flow, moist,
                              selectedCoil(node, AirconControlMode::HumidityPriority));
    const auto feasible = [&](double t) { return probe(t).supplyX <= node.aircon_step.humidity_supply_request; };
    if (!feasible(lo)) return std::min(data.indoorTemp, lo);
    return std::min(data.indoorTemp, aircon::capacity::bisectFeasibleBoundary(
        lo, std::max(lo, data.indoorTemp), feasible, 35, 0.));
}

double coolingCapacityAtFloor(const AirconValidationData& data,
        const VertexProperties& node, double flow, bool moist) {
    const auto law = aircon::humidity_control::simultaneous(node)
        ? CoilLaw::Saturation : selectedCoil(node, AirconControlMode::HumidityPriority);
    auto probe = coolingProbe(data, node, flow, moist, law);
    return totalHeatCapacity(probe(minimumCoolingOutletTemperature(data, node, flow, moist)));
}

namespace {
double supplyHumidityRecomputeTol(double humidityAbsTol) {
    return std::min((humidityAbsTol > 0.0) ? humidityAbsTol : aircon::tol::kSupplyX, 1e-7);
}
} // namespace

bool supplyHumidityNeedsUpdate(const VertexProperties& node,
                                const LatentProcessResult& loads,
                                double humidityAbsTol) {
    return !std::isfinite(node.current_x) ||
        !unsaturatedBeforeAndAfterSerialization(node.current_t, node.current_x) ||
        std::abs(node.current_x - loads.supplyX) > supplyHumidityRecomputeTol(humidityAbsTol);
}

bool applySupplyHumidityToAirconNode(ThermalNetwork& thermalNetwork,
                                     const std::string& airconKey,
                                     const LatentProcessResult& loads,
                                     double humidityAbsTol,
                                     double relaxation,
                                     bool coupledEnthalpy,
                                     bool contracting) {
    auto& node = thermalNetwork.getNode(airconKey);
    const bool limitChanged = node.aircon_step.humidity_capacity_limited != loads.humidityCapacityLimited;
    node.aircon_step.humidity_capacity_limited = loads.humidityCapacityLimited;
    const double newRemoval = std::max(0.0, loads.condensationRateKgPerS);
    const bool wasPassthrough = airconHumidityPassthrough(node);
    // A dry coil is an exact algebraic mixing problem. Release the old wet
    // boundary immediately; the next network solve tests the dry active set.
    // If it becomes wet, the normal forward coil reinstates its boundary.
    // Copying return humidity through a retained zero-removal boundary would
    // instead create a slow recirculation fixed point and lose convergence.
    node.aircon_moisture_removal_kg_s = newRemoval;
    const bool passthrough = airconHumidityPassthrough(node);
    if (passthrough) return !wasPassthrough || limitChanged;
    bool changed = wasPassthrough || supplyHumidityNeedsUpdate(node, loads, humidityAbsTol);
    if (!changed) {
        for (const auto& constraint : aircon::network_utils::supplyOutlets(thermalNetwork, node)) {
            if (!constraint.supplyXUpperBound) continue;
            const auto& outlet = thermalNetwork.getGraph()[constraint.vertex];
            if (!unsaturatedBeforeAndAfterSerialization(outlet.current_t, outlet.current_x)) {
                changed = true;
                break;
            }
        }
    }
    // Relax the boundary iteration, but test its unrelaxed defect above.
    // An actually supersaturated node/plenum triggers an immediate conservative
    // target and a re-solve. Do not chase a sub-tolerance drift of that target
    // when the solved double AND serialized float states are unsaturated.
    if (changed) {
        // With coupled enthalpy, T_out moves when x changes. Projecting an
        // intermediate iterate onto saturation at the OLD temperature can
        // jump straight across the wet/dry transition. Dampen the trial only.
        // The coil target and the unrelaxed acceptance checks above still
        // enforce saturation at the recomputed state.
        if (coupledEnthalpy) {
            // For a contracting residual at the same operating point, a
            // humidistat can approach the coil target without crossing it.
            // Reheat has a separate water-balance request and keeps its cap.
            const double steadyCap = aircon::humidity_control::enabled(node) ? 1.0 : 0.5;
            const double cap = aircon::humidity_control::simultaneous(node) ? 0.75 :
                               (contracting ? steadyCap : 0.25);
            relaxation = std::min(relaxation, cap);
        }
        const double mixed = std::isfinite(node.current_x)
            ? node.current_x + relaxation * (loads.supplyX - node.current_x) : loads.supplyX;
        node.current_x = coupledEnthalpy ? mixed : std::clamp(mixed, 0.0, loads.supplyXUpperBound);
    }
    return changed || limitChanged;
}

bool applyPassthroughHumidityToAirconNode(ThermalNetwork& thermalNetwork,
                                          const std::string& airconKey,
                                          double humidityAbsTol) {
    auto& node = thermalNetwork.getNode(airconKey);
    (void)humidityAbsTol;
    const bool changed = !airconHumidityPassthrough(node) || node.aircon_step.humidity_capacity_limited;
    node.aircon_step.humidity_capacity_limited = false;
    node.aircon_moisture_removal_kg_s = 0.0;
    return changed;
}

} // namespace aircon::latent

// The humidistat has solved a dry-return mixing trial with zero requested
// coil duty. Its temperature root is accepted at kTempBandK, not at
// floating-point roundoff. Do not enter the compressor model for that
// residual; genuine sensible, latent and reheat requests retain their loads.
bool aircon::latent::settledDryFanTrial(const VertexProperties& unit, const AirconValidationData& data,
                        const aircon::latent::LatentProcessResult& loads, bool fanTrialDone) {
    return fanTrialDone && unit.aircon_step.humidity_overcool_hold &&
        aircon::humidity_control::enabled(unit) &&
        !unit.aircon_step.humidity_demand &&
        loads.latentHeatCapacity == 0. && loads.reheatCapacity == 0. &&
        std::abs(data.indoorX - loads.supplyX) <= aircon::tol::kDryCoilX &&
        std::abs(data.indoorTemp - data.airconTemp) <= aircon::tol::kTempBandK;
}
