#pragma once

#include "aircon/aircon_capacity.h"
#include <cstdlib>
#include <string_view>

namespace aircon::capacity {

inline bool heatingConstraintEnabled(const VertexProperties& unit) {
    if (unit.model != "CRIEPI" || unit.in_node != unit.set_node ||
        unit.current_mode != AirconRequestedMode::Heating ||
        unit.control_mode != AirconControlMode::TemperaturePriority) return false;
    const char* flag = std::getenv("VTSIMNX_BETA_HVAC_CONSTRAINTS");
    return flag && std::string_view(flag) == "1";
}

} // namespace aircon::capacity
