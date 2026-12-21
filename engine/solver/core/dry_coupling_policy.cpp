#include "core/coupling_options.h"
#include "core/dry_coupling.h"
#include "aircon/aircon_airflow.h"
#include "hrv/hrv_controller.h"
#include "network/humidity_network.h"

#include <boost/range/iterator_range.hpp>

namespace beta_coupling {
namespace {

const char* passiveMode(const VentilationNetwork& vent, const ThermalNetwork& thermal, bool moist) {
    const auto& tg = thermal.getGraph();
    // Only passive moisture transport may follow the non-HVAC shortcut.
    constexpr std::size_t maxUnknowns = 64;
    std::size_t temperatures = 0, pressures = 0;
    bool hasHumidity = false;
    for (auto v : boost::make_iterator_range(boost::vertices(tg))) {
        if (tg[v].type == "hrv") return nullptr;
        if (moist && tg[v].calc_x) {
            if (tg[v].moisture_capacity != 0.0) return nullptr;
            hasHumidity = true;
        }
        if (tg[v].calc_t && ++temperatures > maxUnknowns) return nullptr;
    }
    if (!temperatures) return nullptr;
    const auto& vg = vent.getGraph();
    for (auto v : boost::make_iterator_range(boost::vertices(vg))) {
        if (vg[v].calc_p && temperatures + ++pressures > maxUnknowns) return nullptr;
    }
    if (!pressures) return nullptr;
    if (!moist) return "newton_direct";
    if (!hasHumidity) return nullptr;
    for (auto e : boost::make_iterator_range(boost::edges(tg)))
        if (tg[e].moisture_conductance != 0.0) return nullptr;
    for (auto e : boost::make_iterator_range(boost::edges(vg)))
        if (vg[e].current_humidity_generation != 0.0) return nullptr;
    // This path continues through humidity and the outer convergence checks.
    return "newton_hvac";
}

// Model checks circulation, independent setpoint rows and physical heat limits.
bool eligibleMoistAircon(const VertexProperties& node, bool densityDependent) {
    if (!node.calc_t || node.v != 0. || node.moisture_capacity != 0. ||
        node.control_mode != AirconControlMode::TemperaturePriority) return false;

    const bool cooling = node.current_mode == AirconRequestedMode::Cooling;
    const bool requested = cooling || node.current_mode == AirconRequestedMode::Heating;
    if (node.on) {
        if (!requested || node.aircon_control_state != AirconControlState::SetpointControlled)
            return false;
        // Cooling reduction requires a linear water operator.
        if (cooling && densityDependent) return false;
    } else if (node.aircon_control_state != AirconControlState::Off ||
               (!requested && node.current_mode != AirconRequestedMode::Off)) return false;
    if (!(node.on && cooling) && node.aircon_moisture_removal_kg_s != 0.) return false;

    // A duct needs an established fan setting. A direct unit has fixed flow.
    if (aircon::airflow::isDuctCentralModel(node))
        return node.on && node.calc_p && node.in_node != node.set_node &&
               node.current_pre_temp == node.current_requested_pre_temp;
    return !node.calc_p && node.in_node == node.set_node &&
           (node.model == "RAC" || node.model == "CRIEPI");
}

const char* canonicalMode(const char* mode) {
    return mode && std::string_view(mode) == "newton_moist_repeat" ? "newton_moist_coupled" : mode;
}

const char* moistPtMode(const SimulationConstants& c) {
    // The energy equation is selected by input. Only the numerical method
    // defaults to PTX. An explicit 0 retains a sequential reference.
    const char* mode = canonicalMode(std::getenv("VTSIMNX_BETA_MOIST_PT"));
    if (mode && std::string_view(mode) != "newton_moist_coupled") return nullptr;
    if (!c.pressureCalc || !c.temperatureCalc || !c.humidityCalc ||
        !c.moistureCouplingEnabled || c.temperatureRelaxation != 1. ||
        c.humidityRelaxation != 1.) return nullptr;
    return "newton_moist_coupled";
}

} // namespace

bool reducedMoistTopology(const ThermalNetwork& thermal, bool densityDependent) {
    const auto& graph = thermal.getGraph();
    for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
        const auto& node = graph[v];
        if (node.type == "aircon" && !eligibleMoistAircon(node, densityDependent)) return false;
        if (node.type == "hrv" && (node.calc_t || node.calc_x)) return false;
        if (node.type == "layer" && (node.calc_x || node.calc_p || node.v != 0. ||
                                     node.moisture_capacity != 0.)) return false;
    }
    // Model checks the actual assembled row counts and independent setpoints.
    return true;
}

const char* selectedMode(const VentilationNetwork& vent, const ThermalNetwork& thermal,
                         const SimulationConstants& constants) {
    if (const char* mode = canonicalMode(coupling_options::requestedMode())) return mode;
    if (constants.moistEnthalpyEnabled) return moistPtMode(constants);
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
    for (auto v : boost::make_iterator_range(boost::vertices(tg))) {
        const auto& ac = tg[v];
        if (ac.type != "aircon") continue;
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
