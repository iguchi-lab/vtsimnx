#include <cmath>
#include "core/coupling_options.h"
#include "core/dry_coupling.h"
#include "aircon/aircon_airflow.h"
#include "hrv/hrv_controller.h"
#include "network/humidity_network.h"

namespace beta_coupling {
namespace {

const char* passiveMode(const VentilationNetwork& vent, const ThermalNetwork& thermal, bool moist) {
    const auto& tg = thermal.getGraph();
    // With fixed density, sensible heat and no latent feedback, X is
    // downstream of P,T even with moisture sources and material storage.
    std::size_t temperatures = 0, pressures = 0;
    bool hasHumidity = false;
    for (auto v : tg.vertices()) {
        if (tg[v].type == "hrv") return nullptr;
        hasHumidity |= tg[v].calc_x;
        if (tg[v].calc_t && ++temperatures > kReducedUnknownLimit) return nullptr;
    }
    if (!temperatures) return nullptr;
    const auto& vg = vent.getGraph();
    for (auto v : vg.vertices()) {
        if (vg[v].calc_p && temperatures + ++pressures > kReducedUnknownLimit) return nullptr;
    }
    if (!pressures) return nullptr;
    if (!moist) return "newton_direct";
    return hasHumidity ? "newton_hvac" : nullptr;
}

// Model checks circulation, independent setpoint rows and physical heat limits.
bool eligibleMoistAircon(const VertexProperties& node, bool refreshDuctLimit) {
    if (!node.calc_t || node.v != 0. || node.moisture_capacity != 0. ||
        node.control_mode != AirconControlMode::TemperaturePriority) return false;

    const bool duct = aircon::airflow::isDuctCentralModel(node);
    const bool refresh = duct && refreshDuctLimit && node.on;
    const bool cooling = node.current_mode == AirconRequestedMode::Cooling;
    const bool requested = cooling || node.current_mode == AirconRequestedMode::Heating;
    if (node.on) {
        const auto expected = refresh ? AirconControlState::CapacityLimited
                                      : AirconControlState::SetpointControlled;
        if (!requested || node.aircon_control_state != expected) return false;
    } else if (node.aircon_control_state != AirconControlState::Off ||
               (!requested && node.current_mode != AirconRequestedMode::Off)) return false;
    if (!(node.on && cooling) && node.aircon_moisture_removal_kg_s != 0.) return false;

    // A duct needs an established fan setting. A direct unit has fixed flow.
    if (duct)
        return node.calc_p && node.in_node != node.set_node &&
               (!node.on || refresh || node.current_pre_temp == node.current_requested_pre_temp);
    return !node.calc_p && node.in_node == node.set_node &&
           (node.model == "RAC" || node.model == "CRIEPI");
}

const char* moistPtMode(const SimulationConstants& c) {
    // The energy equation is selected by input. Only the numerical method
    // defaults to PTX. An explicit 0 retains a sequential reference.
    const char* mode = std::getenv("VTSIMNX_BETA_MOIST_PT");
    if (mode && std::string_view(mode) != "newton_moist_coupled") return nullptr;
    return supportsWaterElimination(c) ? "newton_moist_coupled" : nullptr;
}

} // namespace

bool supportsWaterElimination(const SimulationConstants& c) {
    return c.pressureCalc && c.temperatureCalc && c.humidityCouplingActive() &&
           c.temperatureRelaxation == 1. && c.humidityRelaxation == 1.;
}

bool eligibleMoistState(const ThermalNetwork& thermal, bool refreshDuctLimit) {
    const auto& graph = thermal.getGraph();
    for (auto v : graph.vertices()) {
        const auto& node = graph[v];
        if (!std::isfinite(node.current_x) || node.current_x < 0.) return false;
        if (node.type == "aircon" && !eligibleMoistAircon(node, refreshDuctLimit)) return false;
        if (node.type == "hrv" && (node.calc_t || node.calc_x)) return false;
        if (node.type == "layer" && (node.calc_x || node.calc_p || node.v != 0. ||
                                     node.moisture_capacity != 0.)) return false;
    }
    // Model checks the actual assembled row counts and independent setpoints.
    return true;
}

const char* selectedMode(const VentilationNetwork& vent, const ThermalNetwork& thermal,
                         const SimulationConstants& constants) {
    if (const char* mode = coupling_options::requestedMode()) return mode;
    if (constants.needsCoupledHumidity()) return moistPtMode(constants);
    if (!constants.pressureCalc || !constants.temperatureCalc ||
        constants.concentrationCalc ||
        constants.ventilationMoistDensity || constants.temperatureRelaxation != 1.0)
        return nullptr;
    const bool moist = constants.humidityCalc;
    if (moist && (!constants.moistureCouplingEnabled || constants.humidityRelaxation != 1.0 ||
                  constants.latentCouplingMode != 0 || coupling_options::condensation().enabled()))
        return nullptr;
    // This is a numerical choice only. Equipment load and fan models
    // continue to read the explicit environment setting, never this default.
    const auto& tg = thermal.getGraph();
    unsigned units = 0;
    for (auto v : thermal.nodeGroups().aircons) {
        const auto& ac = tg[v];
        if (++units > 4 || ac.control_mode != AirconControlMode::TemperaturePriority)
            return nullptr;
        if (!aircon::airflow::isDuctCentralModel(ac) &&
            ((ac.model != "RAC" && ac.model != "CRIEPI") || ac.in_node != ac.set_node))
            return nullptr;
    }
    if (units) {
        if (constants.timestep < 60 || constants.timestep > 3600 ||
            (!moist && coupling_options::condensation().enabled()))
            return nullptr;
        return "auto_hvac";
    }

    return passiveMode(vent, thermal, moist);
}

} // namespace beta_coupling
