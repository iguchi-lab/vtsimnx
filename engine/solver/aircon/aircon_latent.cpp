#include "network/humidity_network.h"
#include "aircon/aircon_latent.h"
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

inline std::string readLatentMethod(const VertexProperties& nodeProps) {
    const auto& spec = nodeProps.ac_spec;
    if (!spec.is_object() || !spec.contains("latent_method") || !spec["latent_method"].is_string()) {
        return nodeProps.control_mode == AirconControlMode::TemperaturePriority ? "rh95" : "ideal_coil";
    }
    return toLowerCopy(spec["latent_method"].get<std::string>());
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
        double x, double mass, bool enthalpy, CoilPartials* partials) {
    AirconValidationData data{};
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
    const std::string method = readLatentMethod(node);
    return method == "bf" || method == "coil_aoaf" || method == "aoaf" || method == "literature";
}

double effectiveBypassFactor(const VertexProperties& node, double actualFlowM3s) {
    const double referenceBF = readBypassFactor(node);
    if (!(actualFlowM3s > 0.0) || referenceBF == 0.0) return 0.0;
    if (node.ac_spec.is_object() && !node.ac_spec.value("bf_flow_correction", true)) return referenceBF;
    const auto reference = referenceFlow(node);
    // Older/minimal models without a rated/reference airflow retain a fixed BF.
    if (!reference) return referenceBF;
    return std::exp(std::log(referenceBF) * *reference / actualFlowM3s);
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
        if (aircon::humidity_control::dewPoint(xIn) > result.coilTemp) {
            const double hr = std::max(0.0, archenv::vapor_enthalpy(result.coilTemp) *
                kx * (xs-result.coilX) * readCoilSurfaceArea(nodeProps));
            // Report watts become water removal using the common energy ledger.
            result.supplyX = xIn - hr / (archenv::vapor_latent_heat(tOut) * kAirDensity * flow);
            result.regime = "coil_wet";
            if (partials && hr > 0.) {
                // te = Tout for the sensible input. Differentiate mean
                // humidity, surface temperature, then condensate hr/(m L).
                const double m = kAirDensity*flow, drop = ts-result.coilTemp;
                const double cp = archenv::SPECIFIC_HEAT_WATER_VAPOR;
                const double L = archenv::vapor_latent_heat(tOut);
                const double H = archenv::vapor_enthalpy(result.coilTemp);
                const double sat = result.coilTemp > -80. ?
                    archenv::absolute_humidity_slope(result.coilTemp,100.) : 0.;
                const double removal = hr/(m*L);
                auto derivative = [&](double di, double dout, double dx, double dm, double de) {
                    const double ds = .5*(dx+de);
                    const double dkOverK = .037*dm/(m*kx);
                    const double dc = .5*(di+dout) - drop*(dm/m + (di-dout)/(tIn-tOut)
                        - dkOverK - kx*cp*ds/alpha);
                    return dx - removal*(cp*dc/H + dkOverK + (ds-sat*dc)/(xs-result.coilX)
                        + archenv::LATENT_HEAT_VAPORIZATION_T_COEFF*dout/L - dm/m);
                };
                const double deOut = xe < xIn && te > -80. ?
                    archenv::absolute_humidity_slope(te,100.) : 0.;
                *partials = {derivative(1,0,0,0,0), derivative(0,1,0,0,deOut),
                             derivative(0,0,1,0,xe == xIn), derivative(0,0,0,1,0)};
            }
        }
    }
}

void applyBypassCoil(const VertexProperties& nodeProps, double tIn, double tOut, double xIn,
                    double airFlowRate, LatentProcessResult& result, CoilPartials* partials) {
    const double flow = std::abs(airFlowRate);
    result.effectiveBypassFactor = effectiveBypassFactor(nodeProps, flow);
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
    if (partials && result.coilX < xIn) {
        const double bf = result.effectiveBypassFactor;
        const double db = bf > 0. && referenceFlow(nodeProps) &&
            nodeProps.ac_spec.value("bf_flow_correction",true)
            ? -bf*std::log(bf)/(kAirDensity*flow) : 0.;
        const double slope = result.coilTemp > -80. ?
            archenv::absolute_humidity_slope(result.coilTemp,100.) : 0.;
        const double dTemp = contact > 1e-12 ? -(tIn-tOut)*db/(contact*contact) : 0.;
        *partials = {contact*slope*(1.-1./effectiveness),contact*slope/effectiveness,
                     bf,db*(xIn-result.coilX)+contact*slope*dTemp};
    }
    result.regime = "bypass_factor";
}

} // namespace

LatentProcessResult estimateLatentProcess(const AirconValidationData& validData,
                                          OperationMode operationMode,
                                          double sensibleHeatCapacity,
                                          double airFlowRate,
                                          const VertexProperties& nodeProps,
                                          bool moistEnthalpyEnabled,
                                          CoilPartials* partials) {
    if (partials) *partials = {};
    moistEnthalpyEnabled = moistEnthalpyEnabled || nodeProps.aircon_step.rac_enthalpy_load;
    LatentProcessResult result;
    result.sensibleHeatCapacity = std::max(0.0, sensibleHeatCapacity);
    result.supplyX = std::max(0.0, validData.indoorX);

    if (operationMode != OperationMode::Cooling) {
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
    auto rhPercent = [&](double x) {
        const double vaporPressure = archenv::STANDARD_ATMOSPHERIC_PRESSURE * x / (0.622 + x);
        return 100.0 * vaporPressure / archenv::saturation_vapor_pressure(tOut);
    };
    auto finishCooling = [&]() {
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
        result.latentHeatCapacity = result.condensationRateKgPerS * archenv::vapor_latent_heat(tOut);
        if (moistEnthalpyEnabled) {
            const double qTotal = thermal_moist_air::processedEnthalpyHeatW(
                tIn, xIn, tOut, result.supplyX, airFlowRate, /*heating=*/false);
            const double sensible = -thermal_moist_air::signedSensibleHeatW(
                tIn, xIn, tOut, result.supplyX, std::abs(airFlowRate), true);
            result.sensibleHeatCapacity = std::clamp(sensible, 0.0, qTotal);
            result.latentHeatCapacity = std::max(0.0, qTotal - result.sensibleHeatCapacity);
        }
        return result;
    };

    if (aircon::humidity_control::simultaneous(nodeProps)) {
        const double request = std::isfinite(nodeProps.aircon_step.humidity_supply_request)
            ? nodeProps.aircon_step.humidity_supply_request : xIn;
        const double wetCoilFloor = saturationHumidityUpperBound(nodeProps.min_coil_temperature);
        result.regime = "room_humidistat_reheat";
        // Simultaneous temperature/RH control uses an ideal cooling coil and
        // explicit reheat. Humidity priority uses its selected coil below.
        const double desiredX = std::max(wetCoilFloor, request);
        auto evaluate = [&](double x) {
            result.supplyX = std::clamp(x, 0.0, std::min(xIn, result.supplyXUpperBound));
            finishCooling();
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
        std::string source;
        const auto limit = aircon::capacity::resolveMaxHeatCapacity(nodeProps, operationMode, source);
        if (limit && totalHeatCapacity(result) > *limit) {
            double lo = result.supplyX, hi = std::min(xIn, result.supplyXUpperBound);
            double fLo = totalHeatCapacity(result) - *limit;
            evaluate(hi);
            double fHi = totalHeatCapacity(result) - *limit;
            if (fHi <= 0.0) {
                // Meet the temperature load first when the combined
                // request is infeasible; keep the RH shortfall visible.
                // 全熱は吹出湿度について単調なので、挟み込みを保つ Illinois 法で
                // 能力上限の吹出湿度を求める（二分法 50 回の代わり。数回で収束する）。
                // 解は常に能力以内の側（hi）を採る。
                const double xTol = aircon::tol::kDryCoilX * 1e-2;  // 1e-12 kg/kg(DA)
                const double fTol = 1e-9 * std::max(1.0, std::abs(*limit));
                int side = 0;
                double fHiTrue = fHi;  // Illinois の重み付け前の f(hi)
                for (int i = 0; i < 60 && hi - lo > xTol && -fHiTrue > fTol; ++i) {
                    double mid = (lo * fHi - hi * fLo) / (fHi - fLo);
                    if (!(mid > lo && mid < hi)) mid = 0.5 * (lo + hi);
                    evaluate(mid);
                    const double fMid = totalHeatCapacity(result) - *limit;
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
            // If even the warmest/driest-feasible state exceeds capacity,
            // the common temperature/capacity search handles it.
        }
        return result;
    }

    // Temperature priority has no independent dehumidifier or reheat coil.
    // pre_rh is an unmet-humidity threshold only: water removal must follow
    // the temperature-driven cooling process and the selected latent method.
    // Humidity priority uses the same forward coil below; the controller
    // searches its temperature and airflow without an independent dehumidifier.

    if (!(tIn > tOut)) {
        result.regime = "no_temperature_drop";
        return finishCooling();
    }

    const std::string latentMethod = readLatentMethod(nodeProps);
    if (latentMethod == "none" || latentMethod == "rh100" || latentMethod == "ideal_coil") {
        result.regime = "saturation_only";
        return finishCooling();
    }

    if (latentMethod == "bf") {
        applyBypassCoil(nodeProps,tIn,tOut,xIn,airFlowRate,result,partials);
    } else if (usesPhysicalCoil(nodeProps)) {
        applyAoafCoil(nodeProps,tIn,tOut,xIn,airFlowRate,result,partials);
    } else {
        result.regime = "rh95";
        const double x95 = std::max(0.0, archenv::absolute_humidity(tOut, kDefaultSupplyRhPercent));
        result.supplyX = std::min(xIn, x95);
        if (partials && x95 < xIn)
            *partials = {0.,archenv::absolute_humidity_slope(tOut,kDefaultSupplyRhPercent),0.,0.};
    }
    return finishCooling();
}

namespace {
LatentProcessResult coolingAtTemperature(const AirconValidationData& data,
        const VertexProperties& node, double flow, bool moist, double temperature) {
    auto probe = data;
    probe.airconTemp = temperature;
    probe.additionalSupplyXUpperBound = std::numeric_limits<double>::infinity();
    auto probeNode = node;
    probeNode.control_mode = AirconControlMode::HumidityPriority; // evaluate the selected coil, without reheat
    const double sensible = kAirDensity * flow * kAirSpecificHeat * std::max(0.0, data.indoorTemp-temperature);
    return estimateLatentProcess(probe, OperationMode::Cooling, sensible, flow, probeNode, moist);
}
}

double minimumCoolingOutletTemperature(const AirconValidationData& data,
        const VertexProperties& node, double flow, bool moist) {
    const std::string method = readLatentMethod(node);
    if (aircon::humidity_control::simultaneous(node) ||
        (method != "bf" && method != "coil_aoaf" && method != "aoaf" && method != "literature"))
        return node.min_coil_temperature;
    if (data.indoorTemp <= node.min_coil_temperature) return node.min_coil_temperature;
    if (method == "bf") {
        const double bf = effectiveBypassFactor(node, flow);
        return bf*data.indoorTemp + (1.0-bf)*node.min_coil_temperature;
    }
    if (!(coolingCoilMassTransferCoefficient(flow, readCoilFaceArea(node)) > 0.0))
        return data.indoorTemp;
    double lo = node.min_coil_temperature, hi = data.indoorTemp;
    if (coolingAtTemperature(data, node, flow, moist, lo).coilTemp >= node.min_coil_temperature) return lo;
    for (int i = 0; i < 40; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (coolingAtTemperature(data, node, flow, moist, mid).coilTemp < node.min_coil_temperature) lo = mid;
        else hi = mid;
    }
    return hi;

}

double humidityRequestedOutletTemperature(const AirconValidationData& data,
        const VertexProperties& node, double flow, bool moist) {
    const std::string method = readLatentMethod(node);
    if (method == "ideal_coil" || method == "none" || method == "rh100")
        return std::min(data.indoorTemp, std::max(node.min_coil_temperature,
            aircon::humidity_control::dewPoint(node.aircon_step.humidity_supply_request)));
    double lo = minimumCoolingOutletTemperature(data, node, flow, moist);
    double hi = std::max(lo, data.indoorTemp);
    if (coolingAtTemperature(data, node, flow, moist, lo).supplyX > node.aircon_step.humidity_supply_request)
        return std::min(data.indoorTemp, lo); // infeasible: leave the room shortfall visible
    for (int i = 0; i < 35; ++i) {
        const double mid = (lo+hi)/2.0;
        if (coolingAtTemperature(data, node, flow, moist, mid).supplyX > node.aircon_step.humidity_supply_request) hi = mid;
        else lo = mid;
    }
    return std::min(data.indoorTemp, lo);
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
        for (const auto& constraint : aircon::network_utils::passiveSupplyOutletConstraints(thermalNetwork, node)) {
            const auto& outlet = thermalNetwork.getNode(constraint.outletKey);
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
            // The simultaneous controller solves a water-balance request
            // with a separate reheat coil. A quarter step can exhaust the
            // boundary budget even for a steadily contracting residual.
            const double cap = aircon::humidity_control::simultaneous(node) ? 0.75 :
                               (contracting ? 0.5 : 0.25);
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
