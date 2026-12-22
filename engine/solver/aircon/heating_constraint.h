#pragma once

#include "aircon/aircon_capacity.h"
#include "core/coupling_options.h"
#include "core/auto_hvac.h"

namespace aircon::capacity {

inline bool directCapacityEnabled() {
    return coupling_options::constraints().enabled(true);
}

inline bool usesRoomEnthalpy(const VertexProperties& nodeProps) {
    const auto* beta = coupling_options::requestedMode();
    const bool rac = nodeProps.model == "RAC";
    // Explicit HVAC comparison modes historically included RAC enthalpy
    // even when the active constraints were disabled.
    const bool equipment = (directCapacityEnabled() && (rac || nodeProps.model == "CRIEPI")) ||
        (rac && beta && beta_coupling::usesHvacLoads(beta));
    return equipment &&
        nodeProps.in_node == nodeProps.set_node &&
        nodeProps.control_mode == AirconControlMode::TemperaturePriority;
}

// A direct return-to-room humidistat without independent reheat can
// request the existing coupled capacity complementarity. The outer
// controller, not the nonlinear iteration, owns this command.
inline bool ptxHumidityCapacityEligible(const VertexProperties& unit) {
    return unit.on && (unit.model == "RAC" || unit.model == "CRIEPI") &&
        !unit.in_node.empty() && unit.in_node == unit.set_node &&
        unit.current_mode == AirconRequestedMode::Cooling &&
        unit.control_mode == AirconControlMode::HumidityPriority &&
        std::isfinite(unit.current_pre_rh);
}

inline bool ptxHumidityCapacityRequested(const VertexProperties& unit) {
    return ptxHumidityCapacityEligible(unit) &&
        std::isfinite(unit.aircon_step.ptx_humidity_capacity_target);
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
