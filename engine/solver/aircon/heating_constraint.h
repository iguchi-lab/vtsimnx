#pragma once

#include "aircon/aircon_capacity.h"
#include "core/coupling_options.h"
#include "core/thermal/thermal_moist_air.h"

namespace aircon::capacity {

// Heating conserves X. Include vapour cp when humidity is calculated,
// even if the room energy equation transports only sensible heat.
inline double heatingConductance(double equivalentFlow, double x, bool humidity) {
    const double cp = humidity ? thermal_moist_air::moistAirCp(x) : archenv::SPECIFIC_HEAT_AIR;
    return thermal_moist_air::massFlowKgPerS(equivalentFlow) * cp;
}

inline bool directCapacityEnabled() {
    return coupling_options::constraints().enabled(true);
}

inline bool heatingConstraintEligible(const VertexProperties& unit) {
    return unit.model == "CRIEPI" && unit.in_node == unit.set_node &&
        unit.current_mode == AirconRequestedMode::Heating &&
        unit.control_mode == AirconControlMode::TemperaturePriority;
}

inline bool heatingConstraintEnabled(const VertexProperties& unit) {
    return heatingConstraintEligible(unit) && directCapacityEnabled();
}

} // namespace aircon::capacity
