#pragma once

#include "aircon/aircon_capacity.h"
#include "core/coupling_options.h"

namespace aircon::capacity {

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
