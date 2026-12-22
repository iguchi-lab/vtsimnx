#pragma once

#include "aircon/aircon_capacity.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_tolerances.h"
#include "core/thermal/thermal_moist_air.h"

namespace beta_coupling {

// Invert the same h(T,x) used by the capacity controller at the current
// supply humidity. xOut is recomputed for each cooling/dehumidification trial.
inline std::optional<double> racOutletLimit(double inlet, double xIn, double xOut,
                                            double flow, double watts,
                                            bool heating, bool humidity) {
    if (!std::isfinite(inlet) || !std::isfinite(flow) || flow<=aircon::tol::kHasFlowM3s ||
        !std::isfinite(watts) || watts<=0.) return {};
    const double lift = (heating ? watts : -watts)/thermal_moist_air::massFlowKgPerS(flow);
    if (!humidity) return inlet + lift/archenv::SPECIFIC_HEAT_AIR;
    if (!std::isfinite(xIn) || !std::isfinite(xOut) || xIn<0. || xOut<0.) return {};
    const double h = thermal_moist_air::moistAirEnthalpy(inlet,xIn)+lift;
    const double h0 = thermal_moist_air::moistAirEnthalpy(0.,xOut);
    const double slope = thermal_moist_air::moistAirEnthalpy(1.,xOut)-h0;
    if (!(slope>0.) || !std::isfinite(h)) return {};
    return (h-h0)/slope;
}

// #291: screen a frozen direct-return RAC trial, never clip either temperature.
// The existing controller remains responsible for re-solving a limited state.
inline bool feasibleRacTrial(const VertexProperties& ac, double inlet, double xIn,
                             double outlet, double flow, bool humidity,
                             const char** rejection = nullptr, bool* controlOnly = nullptr,
                             const char** provisional = nullptr) {
    const auto reject = [rejection](const char* reason) {
        if (rejection) *rejection = reason;
        return false;
    };
    if (!std::isfinite(flow) || flow <= aircon::tol::kHasFlowM3s ||
        !std::isfinite(inlet) || !std::isfinite(outlet) ||
        ac.current_mode == AirconRequestedMode::Off) return reject("rac_invalid_state");
    const auto mode = resolveOperationModeForRuntime(ac.current_mode,inlet,outlet);
    const bool heating = mode == OperationMode::Heating;
    // A setpoint trial expresses demand. Only the controller may use it
    // outside the feasible operating range. Final acceptance forbids it.
    const auto demandOnly = [&](const char* reason) {
        if (!controlOnly) return reject(reason);
        *controlOnly = true;
        if (provisional) *provisional = reason;
        return true;
    };
    if (ac.model == "RAC" && (heating ? outlet>60. : outlet<5.)) return demandOnly("rac_temperature_guard");
    const double lift = heating ? outlet-inlet : inlet-outlet;
    if (lift < 0.) return demandOnly("rac_opposite_load");
    std::string source;
    const auto limit = aircon::capacity::resolveMaxHeatCapacity(ac,mode,source);
    if (!limit || !std::isfinite(*limit) || *limit<=0.) return reject("rac_missing_limit");
    const double sensible = thermal_moist_air::massFlowKgPerS(flow) *
                            archenv::SPECIFIC_HEAT_AIR * lift;
    double xOut = xIn;
    if (humidity) {
        if (!std::isfinite(xIn) || xIn<0.) return reject("rac_invalid_humidity");
        AirconValidationData data{};
        data.indoorTemp = inlet;
        data.indoorX = xIn;
        data.airconTemp = outlet;
        data.setTemp = ac.current_pre_temp;
        const auto loads = aircon::latent::estimateLatentProcess(data,mode,sensible,flow,ac,true);
        if (!std::isfinite(loads.supplyX) || loads.reheatCapacity>0.) return reject("rac_latent_or_reheat");
        xOut = loads.supplyX;
    }
    const auto bound = racOutletLimit(inlet,xIn,xOut,flow,*limit,heating,humidity);
    if (!bound || !std::isfinite(*bound)) return reject("rac_invalid_bound");
    if (heating ? outlet > *bound : outlet < *bound) return demandOnly("rac_capacity");
    return true;
}

} // namespace beta_coupling
