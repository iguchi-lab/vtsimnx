#pragma once

#include "aircon/aircon_capacity.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_tolerances.h"
#include "core/thermal/thermal_moist_air.h"

namespace beta_coupling {

// #291: screen a frozen direct-return RAC trial, never clip either temperature.
// The existing controller remains responsible for re-solving a limited state.
inline bool feasibleRacTrial(const VertexProperties& ac, double inlet, double xIn,
                             double outlet, double flow, bool humidity) {
    if (!std::isfinite(flow) || flow <= aircon::tol::kHasFlowM3s ||
        !std::isfinite(inlet) || !std::isfinite(outlet) ||
        ac.current_mode == AirconRequestedMode::Off) return false;
    const auto mode = resolveOperationModeForRuntime(ac.current_mode,inlet,outlet);
    const bool heating = mode == OperationMode::Heating;
    // Keep #286 as a separate numerical guard, not an equipment rating.
    if ((heating && outlet>60.) || (!heating && outlet<5.)) return false;
    const double lift = heating ? outlet-inlet : inlet-outlet;
    if (lift < 0.) return false;
    std::string source;
    const auto limit = aircon::capacity::resolveMaxHeatCapacity(ac,mode,source);
    if (!limit || !std::isfinite(*limit) || *limit<=0.) return false;
    const double sensible = thermal_moist_air::massFlowKgPerS(flow) *
                            archenv::SPECIFIC_HEAT_AIR * lift;
    double demand = sensible;
    if (humidity) {
        if (!std::isfinite(xIn) || xIn<0.) return false;
        AirconValidationData data{};
        data.indoorTemp = inlet;
        data.indoorX = xIn;
        data.airconTemp = outlet;
        data.setTemp = ac.current_pre_temp;
        const auto loads = aircon::latent::estimateLatentProcess(data,mode,sensible,flow,ac,true);
        if (!std::isfinite(loads.supplyX) || loads.reheatCapacity>0.) return false;
        demand = thermal_moist_air::processedEnthalpyHeatW(
            inlet,xIn,outlet,loads.supplyX,flow,heating);
    }
    return std::isfinite(demand) && demand <= *limit;
}

} // namespace beta_coupling
