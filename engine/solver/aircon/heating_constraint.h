#pragma once

#include "aircon/aircon_capacity.h"
#include <cstdlib>
#include <string_view>

namespace aircon::capacity {

inline bool heatingConstraintRequested() {
    const char* flag = std::getenv("VTSIMNX_BETA_HVAC_CONSTRAINTS");
    return flag && std::string_view(flag) == "1";
}

inline bool heatingConstraintEligible(const VertexProperties& unit) {
    return unit.model == "CRIEPI" && unit.in_node == unit.set_node &&
        unit.current_mode == AirconRequestedMode::Heating &&
        unit.control_mode == AirconControlMode::TemperaturePriority;
}

inline bool heatingConstraintEnabled(const VertexProperties& unit) {
    return heatingConstraintEligible(unit) && heatingConstraintRequested();
}

} // namespace aircon::capacity
