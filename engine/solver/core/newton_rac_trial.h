#pragma once

#include "aircon/aircon_capacity.h"
#include "aircon/aircon_airflow.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_operation_mode.h"
#include "aircon/aircon_tolerances.h"
#include "core/thermal/thermal_moist_air.h"

namespace coupled_solver {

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
    const bool externalDuct=controlOnly && ac.in_node != ac.set_node &&
        aircon::airflow::isDuctCentralModel(ac) &&
        (ac.control_mode==AirconControlMode::TemperatureHumidity ||
         ac.control_mode==AirconControlMode::HumidityPriority);
    // Keep #286 as a separate numerical guard, not an equipment rating.
    if ((heating && outlet>60.) || (!heating && outlet<5.)) {
        // At an existing duct fan command, the room-setpoint trial can
        // require an extreme outlet even with a valid sensible demand.
        // Pass its balanced duty to the owning outer fan controller only.
        // The common acceptance gate refuses controlOnly; RAC retains the
        // original guard even when provisional results are requested.
        if (!externalDuct && (!controlOnly || !aircon::airflow::remoteDuctTemperatureControl(ac)))
            return reject("rac_temperature_guard");
        *controlOnly = true;
    }
    const double lift = heating ? outlet-inlet : inlet-outlet;
    // A setpoint equation can request the opposite operation. Only the
    // controller may use that solution, never a standalone prediction.
    if (lift < 0.) {
        if (!controlOnly) return reject("rac_opposite_load");
        *controlOnly = true;
        return true;
    }
    const auto limit = aircon::capacity::resolveMaxHeatCapacity(ac,mode);
    // The explicitly model-less ideal unit has no catalogue rating.
    // All rated models must still supply a finite positive limit.
    if ((!limit && ac.model!="IDEAL") || (limit && (!std::isfinite(*limit) || *limit<=0.)))
        return reject("rac_missing_limit");
    if (humidity && (!std::isfinite(xIn) || xIn<0.)) return reject("rac_invalid_humidity");
    // Only the enthalpy trial has already checked the same coil and reheat constraints.
    if (humidity && !heating && !checkedSupplyX) {
        const auto loads=aircon::latent::evaluateCoolingCoil(
            ac,inlet,outlet,xIn,thermal_moist_air::massFlowKgPerS(flow));
        if (loads.reheatCapacity>0.) return reject("rac_latent_or_reheat");
        checkedSupplyX=loads.supplyX;
    }
    const double xOut = heating ? xIn : checkedSupplyX.value_or(xIn);
    if (humidity && (!std::isfinite(xOut) || xOut < 0.)) return reject("rac_invalid_humidity");
    // Compare watts directly. Flow is the total positive inlet flow at
    // reference density, including the pressure model's density correction.
    const double watts = thermal_moist_air::signedProcessedHeatW(inlet,xIn,outlet,xOut,flow,humidity);
    if (!std::isfinite(watts)) return reject("rac_invalid_bound");
    if (limit && aircon::capacity::runningState(heating ? watts : -watts, *limit) ==
        AirconControlState::CapacityLimited) {
        // Humidity-priority direct equipment has no dedicated temperature-
        // priority coil constraint. Its existing outer controller owns the
        // bounded setpoint; only that controller may use the over-limit demand.
        if (!externalDuct && (!controlOnly || !aircon::capacity::directRoomUnit(ac) ||
            aircon::capacity::directRoomTemperatureControl(ac))) return reject("rac_capacity");
        *controlOnly = true;
    }
    return true;
}

} // namespace coupled_solver
