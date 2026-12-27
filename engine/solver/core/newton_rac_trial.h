#pragma once

#include "aircon/aircon_capacity.h"
#include "core/humidity/coil_boundary.h"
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
    const double slope = thermal_moist_air::moistAirCp(xOut);
    if (!(slope>0.) || !std::isfinite(h)) return {};
    return (h-h0)/slope;
}

// #291: screen a frozen direct-return RAC trial, never clip either temperature.
// The existing controller remains responsible for re-solving a limited state.
inline bool feasibleRacTrial(const VertexProperties& ac, double inlet, double xIn,
                             double outlet, double flow, bool humidity,
                             const char** rejection = nullptr, bool* controlOnly = nullptr,
                             std::optional<double> checkedSupplyX = {}) {
    const auto reject = [rejection](const char* reason) {
        if (rejection) *rejection = reason;
        return false;
    };
    if (!std::isfinite(flow) || flow <= aircon::tol::kHasFlowM3s ||
        !std::isfinite(inlet) || !std::isfinite(outlet) ||
        ac.current_mode == AirconRequestedMode::Off) return reject("rac_invalid_state");
    const auto mode = resolveOperationModeForRuntime(ac.current_mode,inlet,outlet);
    const bool heating = mode == OperationMode::Heating;
    // Keep #286 as a separate numerical guard, not an equipment rating.
    if ((heating && outlet>60.) || (!heating && outlet<5.)) return reject("rac_temperature_guard");
    const double lift = heating ? outlet-inlet : inlet-outlet;
    // A setpoint equation can request the opposite operation. Only the
    // controller may use that solution, never a standalone prediction.
    if (lift < 0.) {
        if (!controlOnly) return reject("rac_opposite_load");
        *controlOnly = true;
        return true;
    }
    std::string source;
    const auto limit = aircon::capacity::resolveMaxHeatCapacity(ac,mode,source);
    if (!limit || !std::isfinite(*limit) || *limit<=0.) return reject("rac_missing_limit");
    if (humidity && (!std::isfinite(xIn) || xIn<0.)) return reject("rac_invalid_humidity");
    // Only the enthalpy trial has already checked the same coil and reheat constraints.
    if (humidity && !heating && !checkedSupplyX) {
        const auto loads=core::humidity::evaluateReducedCoil(
            ac,inlet,outlet,xIn,thermal_moist_air::massFlowKgPerS(flow));
        if (loads.reheatCapacity>0.) return reject("rac_latent_or_reheat");
        checkedSupplyX=loads.supplyX;
    }
    const double xOut = heating ? xIn : checkedSupplyX.value_or(xIn);
    const auto bound = racOutletLimit(inlet,xIn,xOut,flow,*limit,heating,humidity);
    if (!bound || !std::isfinite(*bound)) return reject("rac_invalid_bound");
    const double direction = heating ? 1. : -1.;
    if (aircon::capacity::runningState(direction * outlet, direction * *bound) ==
        AirconControlState::CapacityLimited) return reject("rac_capacity");
    return true;
}

} // namespace beta_coupling
