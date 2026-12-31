#pragma once

#include "aircon/aircon_capacity.h"
#include "aircon/aircon_airflow.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_operation_mode.h"
#include "aircon/aircon_tolerances.h"
#include "core/thermal/thermal_moist_air.h"

#include <string_view>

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
    // Keep #286 as a separate numerical guard, not an equipment rating.
    if ((heating && outlet>60.) || (!heating && outlet<5.)) {
        // At an existing duct fan command, the room-setpoint trial can
        // require an extreme outlet even with a valid sensible demand.
        // Pass its balanced duty to the owning outer fan controller only.
        // The common acceptance gate refuses controlOnly; RAC retains the
        // original guard even when provisional results are requested.
        if (!controlOnly || !aircon::airflow::remoteDuctTemperatureControl(ac))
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
    if (!limit || !std::isfinite(*limit) || *limit<=0.) return reject("rac_missing_limit");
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
    if (aircon::capacity::runningState(heating ? watts : -watts, *limit) ==
        AirconControlState::CapacityLimited) return reject("rac_capacity");
    return true;
}

// A PTX setpoint has already resolved the water-dependent duty. The
// capacity controller can consume an excessive or below-surface-floor demand but cannot accept
// it as a physical operating point. Never change the standalone gate.
inline bool handOffRacCapacity(const VertexProperties& ac, const char* reason, bool* controlOnly) {
    if (!controlOnly || !reason ||
        !aircon::capacity::directRoomTemperatureControl(ac) ||
        (ac.aircon_control_state != AirconControlState::SetpointControlled &&
         ac.aircon_control_state != AirconControlState::CapacityLimited)) return false;
    const std::string_view constraint(reason);
    if (constraint != "rac_capacity" &&
        !(constraint == "cooling_surface_limit" && ac.current_mode == AirconRequestedMode::Cooling &&
          aircon::latent::usesPhysicalCoil(ac))) return false;
    *controlOnly = true;
    return true;
}

} // namespace coupled_solver
