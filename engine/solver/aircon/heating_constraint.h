#pragma once

#include "aircon/aircon_capacity.h"
#include "aircon/hvac_options.h"

namespace aircon::capacity {

inline bool directCapacityEnabled() {
    return ConstraintSetting{}.directEnabled();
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
