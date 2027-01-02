#include <cmath>
#include "core/coupling_options.h"
#include "core/coupled_solver.h"
#include "aircon/aircon_airflow.h"
#include "aircon/aircon_capacity.h"
#include "hrv/hrv_controller.h"
#include "network/humidity_network.h"

namespace coupled_solver {
namespace {

bool validMoistControlState(const VertexProperties& node, bool refresh, bool fixedFan) {
    // An inactive compressor has no controlled heat row. AUTO, heating
    // and cooling requests all use the same passive transport equation.
    if (!node.on) return node.aircon_control_state == AirconControlState::Off;
    if (node.current_mode != AirconRequestedMode::Cooling &&
        node.current_mode != AirconRequestedMode::Heating) return false;
    if (node.aircon_control_state == AirconControlState::CapacityLimited)
        return refresh || fixedFan;
    return !refresh && node.aircon_control_state == AirconControlState::SetpointControlled;
}

// CoupledSystem checks circulation, independent setpoint rows and physical heat limits.
bool eligibleMoistAircon(const VertexProperties& node, bool refreshDuctLimit, bool fixedFan) {
    // Direct circulation and the effective room target are prescribed by
    // equipment control, independently of the building pressure unknowns.
    // The assembled topology still proves fixed, forward circulation.
    const bool fixedFlow = !node.calc_p;
    if (!node.calc_t || node.v != 0. || node.moisture_capacity != 0. ||
        (node.control_mode != AirconControlMode::TemperaturePriority &&
         !aircon::airflow::ductTemperatureControl(node) && !fixedFan && !fixedFlow)) return false;

    const bool duct = aircon::airflow::isDuctCentralModel(node);
    const bool refresh = duct && refreshDuctLimit && node.on;
    const bool cooling = node.current_mode == AirconRequestedMode::Cooling;
    if (!validMoistControlState(node, refresh, fixedFan || fixedFlow)) return false;
    if (!(node.on && cooling) && node.aircon_moisture_removal_kg_s != 0.) return false;

    // Prescribed flow needs no pressure row at the coil. The actual
    // connections and water balance are checked during assembly.
    if (fixedFlow) return !refresh;
    return duct &&
           (!node.on || refresh || node.current_pre_temp == node.current_requested_pre_temp ||
            (fixedFan && (node.aircon_step.humidity_overcool_hold ||
                node.aircon_control_state == AirconControlState::CapacityLimited)));
}

const char* moistPtMode(const SimulationConstants& c) {
    // The energy equation is selected by input. Only the numerical method
    // defaults to PTX. An explicit 0 retains a sequential reference.
    if (coupling_options::moistSequentialReference()) return nullptr;
    return supportsWaterElimination(c) ? TrialMode::moistName : nullptr;
}

} // namespace

bool supportsWaterElimination(const SimulationConstants& c) {
    return (c.pressureCalc || c.temperatureCalc) && (c.pressureCalc || !c.ventilationMoistDensity) &&
           (!c.moistEnthalpyEnabled || c.temperatureCalc) && c.humidityCouplingActive() &&
           (!c.temperatureCalc || (c.temperatureRelaxation>0. && c.temperatureRelaxation<=1.)) &&
           c.humidityRelaxation > 0. && c.humidityRelaxation <= 1.;
}

bool eligibleMoistState(const ThermalNetwork& thermal, FanCommand command) {
    const bool fixedFan = command == FanCommand::Prescribed;
    const auto& graph = thermal.getGraph();
    for (auto v : graph.vertices()) {
        const auto& node = graph[v];
        if (!std::isfinite(node.current_x) || node.current_x < 0.) return false;
        if (node.type == "aircon" && !eligibleMoistAircon(node, command == FanCommand::RefreshLimit, fixedFan)) return false;
        if (node.type == "hrv" && (node.calc_t || node.calc_x)) return false;
        if (node.type == "layer" && (node.calc_x || node.calc_p || node.v != 0. ||
                                     node.moisture_capacity != 0.)) return false;
    }
    // CoupledSystem checks the actual assembled row counts and independent setpoints.
    return true;
}

bool fixedHumidityDuct(const ThermalNetwork& thermal) {
    const auto& aircons = thermal.nodeGroups().aircons;
    if (aircons.size() != 1) return false;
    const auto& unit = thermal.getGraph()[aircons.front()];
    return aircon::airflow::isDuctCentralModel(unit) &&
           (unit.control_mode == AirconControlMode::HumidityPriority ||
            unit.control_mode == AirconControlMode::TemperatureHumidity);
}

// The selected numerical path does not change the equipment's load basis.
static bool eligibleHvacUnit(const VertexProperties& ac, const ThermalNetwork& thermal) {
    return !ac.calc_p ||
           (aircon::airflow::isDuctCentralModel(ac) &&
            (aircon::airflow::ductTemperatureControl(ac) || fixedHumidityDuct(thermal)));
}

const char* selectedMode(const VentilationNetwork&, const ThermalNetwork& thermal,
                         const SimulationConstants& constants) {
    // Automatic HVAC follows the configured energy equation, including
    // when selected explicitly. Preserve overrides for specific methods.
    const char* mode = coupling_options::requestedMode();
    const bool water = constants.needsCoupledHumidity();
    if (mode && !(water && TrialMode(mode).automatic())) return mode;
    if (water) return moistPtMode(constants);
    // Concentration is transported after the accepted thermal state.
    // The configured temperature relaxation bounds the coupled Newton step.
    // A downstream humidity solve is not a coupled unknown.
    const bool moist = constants.humidityCouplingActive();
    // The reduced water solution is exact; the shared outer humidity
    // update applies the user-specified relaxation and checks the final
    // physical state. Relaxation does not change the equation set.
    if (moist && constants.latentCouplingMode != 0) return nullptr;
    const auto& units = thermal.nodeGroups().aircons;
    // A prescribed P or T removes its balance rows, not the water system.
    // prepareMoist validates the equipment before assembly.
    if (!constants.pressureCalc || !constants.temperatureCalc)
        return supportsWaterElimination(constants) ? TrialMode::hvacName : nullptr;
    if (!units.empty()) {
        if (!(constants.timestep > 0.) || !std::isfinite(constants.timestep)) return nullptr;
        const auto& tg = thermal.getGraph();
        for (auto v : units)
            if (!eligibleHvacUnit(tg[v],thermal)) return nullptr;
        return TrialMode::automaticName;
    }

    // Choose the equation set, then let Schur reduction and the actual
    // assembled row counts determine its supported size.
    return moist || hrv::hasRecovery(thermal) ? TrialMode::hvacName : TrialMode::directName;
}

} // namespace coupled_solver

