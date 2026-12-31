#include "aircon/aircon_controller.h"

#include "aircon/aircon_airflow.h"
#include "aircon/aircon_tolerances.h"
#include "aircon/aircon_humidity_control.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_network_utils.h"
#include "network/thermal_network.h"
#include "utils/utils.h"

namespace {
double currentRatio(const VentilationNetwork& network, const VertexProperties& node,
                    double actualFlow, double design) {
    const auto& graph = network.getGraph();
    for (auto e : graph.edges()) {
        const auto& edge = graph[e];
        if (aircon::airflow::connectedAirconFan(graph, e, node.key)) {
            const double rated = edge.fan_curve_rated ? edge.q_max_rated : edge.q_max;
            return rated > 0.0 ? std::clamp(edge.q_max/rated, 0.0, 1.0) : 0.0;
        }
    }
    return std::clamp(std::abs(actualFlow)/design, 0.0, 1.0);
}
} // namespace

void AirconController::captureAirflowCandidate(ThermalNetwork& thermal,
        VentilationNetwork& ventilation, const std::string& key, double ratio) {
    // Save the networks and trial state together. Search history stays outside.
    if (!airflowCandidateSnapshot_) airflowCandidateSnapshot_.emplace();
    auto& snap = *airflowCandidateSnapshot_;
    snap.key=key; snap.ratio=ratio;
    snap.network.capture(thermal.getGraph(), ventilation.getGraph());
    timestep_.captureTrial(snap.trial);
}

bool AirconController::rejectHumidityAirflowCandidate(ThermalNetwork& thermal,
        VentilationNetwork& ventilation, std::ostream& logs, const std::string& detail) {
    if (!airflowCandidateSnapshot_) return false;
    for (auto v:thermal.getGraph().vertices())
        if (!std::isfinite(thermal.getGraph()[v].current_t)) return false;
    auto& snap=*airflowCandidateSnapshot_;
    auto& search=timestep_.humidityAirflowSearch.at(snap.key);
    if (search.complete || search.restoring) return false;
    writeDomainLog(logs,"空調運転点",snap.key+" rejected speculative airflow ratio="+
        std::to_string(search.ratio)+": "+detail);
    search.tried.push_back(search.ratio);
    snap.network.restore(thermal.getGraph(), ventilation.getGraph());
    timestep_.restoreTrial(snap.trial);
    thermal.syncFlowRatesFromVentilationNetwork(ventilation);
    timestep_.humidityAirflowSearch.at(snap.key).ratio=snap.ratio;
    advanceHumidityAirflowSearch(thermal,ventilation,collectProcessFlows(thermal, ventilation),logs);
    return true; // Always solve/validate again before exporting any restored state.
}

aircon::operating_point::CoolingRequest AirconController::coolingRequest(
        ThermalNetwork& thermal, const VertexProperties& node,
        bool temperatureDemand, bool numericalTrial, bool mayCool, bool blocked,
        const FlowRateMap* flows, double restartBandFloorK) const {
    aircon::operating_point::CoolingRequest request;
    request.temperature = temperatureDemand;
    request.humidity = node.aircon_step.humidity_demand;
    request.numericalTrial = numericalTrial;
    request.mayCool = mayCool;
    request.blocked = blocked;
    const double roomT = aircon::network_utils::getControlledRoomTemperature(thermal, node);
    const double reheatBandK = aircon::onoff::restartBandK(0.0, restartBandFloorK);
    request.reheat = aircon::humidity_control::simultaneous(node) &&
        (roomT < node.current_requested_pre_temp - reheatBandK ||
         (node.on && std::isfinite(node.required_heat_w) && node.required_heat_w > aircon::onoff::kLoadDeadbandW));
    if (flows && node.on) {
        const auto context = prepareRuntimeContext(node.key, thermal, node, *flows);
        const auto loads = aircon::latent::estimateLatentProcess(context.validData,
            OperationMode::Cooling, context.heatCapacity, context.airFlowRate, node,
            moistEnthalpyEnabled_);
        request.sensibleW = loads.sensibleHeatCapacity;
        request.latentW = loads.latentHeatCapacity;
        if (request.humidity && std::isfinite(node.aircon_step.humidity_supply_request)) {
            const double water = archenv::DENSITY_DRY_AIR*std::abs(context.airFlowRate)*std::max(0.0,
                context.validData.indoorX-node.aircon_step.humidity_supply_request);
            request.latentW = std::max(request.latentW,
                water*archenv::vapor_latent_heat(context.validData.airconTemp));
        }
    }
    return request;
}

std::string AirconController::invalidCoolingOutlet(ThermalNetwork& thermal, const FlowRateMap& flows) const {
    for (const auto& key : getAirconKeys()) {
        const auto& node = thermal.getNode(key);
        if (!node.on) continue;
        const auto data = validateAirconData(key, thermal, node);
        if (resolveOperationModeForRuntime(node.current_mode, data.indoorTemp, data.airconTemp)
            != OperationMode::Cooling) continue;
        // The reported cooling capacity is nonnegative by definition. Check
        // the signed coil lift before ranking a humidity-priority point.
        if (aircon::humidity_control::enabled(node) && !aircon::humidity_control::simultaneous(node) &&
            data.airconTemp > data.indoorTemp + aircon::tol::kTempBandK &&
            aircon::network_utils::processFlow(thermal, node.in_node, key, &flows).equivalent > aircon::tol::kHasFlowM3s)
            return "Reverse coil duty without reheat: " + key;
        for (const auto& supply : aircon::network_utils::supplyOutlets(thermal, node)) {
            if (supply.supplyXUpperBound) continue;
            const auto& outlet = thermal.getGraph()[supply.vertex];
            if (!aircon::latent::unsaturatedBeforeAndAfterSerialization(outlet.current_t, outlet.current_x))
                return "Supersaturated mixed supply outlet: " + outlet.key;
        }
    }
    return {};
}

// A dry solution can meet both targets even without circulation.
// Test OFF once, after solving the dry fan point, using the same timestep inventory.
std::optional<double> AirconController::dryFanSetpoint(
        ThermalNetwork& thermal, const VertexProperties& node, const FlowRateMap& flows,
        aircon::operating_point::Score score) const {
    if (!score.feasible() ||
        !node.on || node.control_mode != AirconControlMode::HumidityPriority ||
        !timestep_.humidityFanTrialDone.count(node.key)) return {};
    const auto context = prepareRuntimeContext(node.key, thermal, node, flows);
    if (!aircon::latent::settledDryFanTrial(node, context.validData, evaluateLoads(context, node), true)) return {};
    return node.current_requested_pre_temp;
}

namespace {
// At the room floor, project the same sensible duty at a different speed.
// Only a fresh network solve can establish the actual flow and accept a point.
bool mayRemoveWater(const VertexProperties& unit, const AirconValidationData& data,
                    double flow, double scale, bool moist) {
    const double drop = data.indoorTemp - data.airconTemp;
    if (!(drop > 0. && flow > 0. && scale > 0.)) return true;
    const double q = flow * scale;
    const double floor = aircon::latent::minimumCoolingOutletTemperature(data, unit, q, moist);
    const double outlet = std::max(floor, data.indoorTemp - drop / scale);
    const auto coil = aircon::latent::evaluateCoolingCoil(unit, data.indoorTemp, outlet,
        data.indoorX, archenv::DENSITY_DRY_AIR * q, moist);
    return coil.coilTemp > outlet || coil.condensationRateKgPerS > 0.;
}

void applyAirflowPoint(VentilationNetwork& ventilation, VertexProperties& node,
                       const aircon::operating_point::AirflowPoint& point, double design) {
    node.on = point.on;
    node.aircon_control_state = point.on ? AirconControlState::SetpointControlled : AirconControlState::Off;
    if (point.on && point.capacityLimited)
        node.aircon_control_state = AirconControlState::CapacityLimited;
    node.current_pre_temp = point.setpoint;
    node.aircon_step.humidity_overcool_hold = point.on && point.humidityHold;
    node.aircon_step.humidity_capacity_limited = false;
    node.aircon_step.aircon_min_process_hold = false;
    node.aircon_step.humidity_search = {};
    const double target = point.on ? point.ratio * design : node.vol_zero;
    aircon::airflow::applyDuctCentralTargetFlow(
        ventilation, node, OperationMode::Cooling, target,
        aircon::airflow::DuctCentralFlowWrite::humidityCandidate());
}

template<class Context>
void updateGrid(aircon::operating_point::AirflowSearch& search, const VertexProperties& unit,
                aircon::operating_point::Score score, double roomT, bool moist, Context context) {
    if (score.powerW) {
        if (!search.expanded) search.expand([](double) { return true; });
        return;
    }
    if (score.feasible() || search.best.feasible()) return;
    const bool atFloor = unit.on && unit.control_mode == AirconControlMode::HumidityPriority &&
        unit.current_requested_pre_temp - roomT >= unit.max_overcooling - aircon::tol::kTempBandK;
    if (search.expanded) {
        // Stop the ascending scan only after a solved lower speed did better.
        if (atFloor && search.bestPoint.on && search.bestPoint.ratio < search.ratio &&
            score.humidityExcess > search.best.humidityExcess) search.pending.clear();
        return;
    }
    if (!search.pending.empty()) return;
    if (!atFloor || !(search.ratio > 0.)) {
        search.expand([](double) { return true; });
        return;
    }
    const auto c = context();
    search.expand([&](double speed) {
        return mayRemoveWater(unit, c.validData, c.airFlowRate, speed / search.ratio, moist);
    });
}
} // namespace

bool AirconController::startHumidityAirflowSearch(aircon::operating_point::AirflowSearch& search,
        ThermalNetwork& thermal, const VentilationNetwork& ventilation, const VertexProperties& node,
        const FlowRateMap& flows, double actualFlow, double design) const {
    const bool simultaneous = aircon::humidity_control::simultaneous(node);
    const double floor = node.current_requested_pre_temp - node.max_overcooling;
    const double roomT = thermal.getNode(node.set_node).current_t;
    // Do not start cooling in a stopped room that is already below the floor.
    if (!node.on && (!node.aircon_step.humidity_demand ||
        (!simultaneous && roomT < floor - aircon::tol::kTempBandK))) return false;

    const double minimumW = aircon::airflow::minimumProcessHeatW(node, OperationMode::Cooling);
    const auto flowFor = [&](double watts) {
        return aircon::airflow::computeTargetFlowFromProcessedHeat(
            node, OperationMode::Cooling, std::max(1.0, watts), 0.0, minimumW);
    };
    const auto minimumFlow = flowFor(minimumW);
    if (!minimumFlow) return false;
    search.initialized = true;
    search.minimumRatio = std::clamp(*minimumFlow / design, 1e-4, 1.0);
    search.ratio = currentRatio(ventilation, node, actualFlow, design);
    search.tried.push_back(search.ratio);
    // Only humidity priority depends on the initial sensible demand.
    if (!simultaneous) {
        const auto request = coolingRequest(thermal, node, node.on, false, true, false, &flows);
        if (const auto flow = flowFor(request.sensibleW)) search.enqueue(*flow / design);
    }
    return true;
}

bool AirconController::advanceHumidityAirflowSearch(ThermalNetwork& thermal,
        VentilationNetwork& ventilation, const FlowRateMap& flows, std::ostream& logs) {
    // Called only after the complete coupled candidate passed physical checks.
    // Coordinate one equipment search at a time; other units retain their
    // airflow while their temperature/humidity/capacity controls are re-solved.
    for (const auto& key : getAirconKeys()) {
        auto& node = thermal.getNode(key);
        if (!aircon::airflow::isDuctCentralModel(node) ||
            !aircon::humidity_control::enabled(node)) continue;
        const double design = aircon::airflow::designFlowM3s(node, OperationMode::Cooling).value_or(0.);
        if (!design) continue;
        auto& search = timestep_.humidityAirflowSearch[key];
        if (search.complete) continue;
        const auto& room = thermal.getNode(node.set_node);
        const double rh = aircon::humidity_control::relativeHumidityPercent(room.current_t, room.current_x);
        const bool simultaneous = aircon::humidity_control::simultaneous(node);
        const auto watts = [&] {
            return estimatePowerAndCOPForAircon(key, thermal, node, flows, logs, false).first;
        };
        const aircon::operating_point::Score score{
            std::max(0.0, room.current_t-node.current_requested_pre_temp),
            std::max(0.0, rh-node.current_pre_rh),
            simultaneous ? std::optional<double>(watts()) : std::nullopt,
            std::max(0., node.current_requested_pre_temp-room.current_t),
            std::max(0., node.current_pre_rh-rh)};
        const double actualFlow = aircon::network_utils::processFlow(thermal, node.in_node, key, &flows).volume;
        auto finishSelection = [&]() {
            search.complete = true;
            if (logVerbosity_ <= 0) return;
            const double power = score.powerW ? *score.powerW : watts();
            std::ostringstream message;
            message << key << " selected airflow ratio=" << search.ratio
                << ", actual_flow_m3s=" << actualFlow << ", on=" << node.on
                << ", room_T_C=" << room.current_t << ", room_RH=" << rh
                << ", humidity_unmet_pp=" << score.humidityExcess
                << ", power_W=" << power << ", requirements_met=" << score.feasible();
            writeDomainLog(logs, "空調運転点", message.str());
        };
        if (search.restoring) {
            finishSelection();
            continue;
        }
        const auto fanSetpoint = dryFanSetpoint(thermal, node, flows, score);
        const bool solvedAlternative = search.initialized;
        if (solvedAlternative) {
            search.tried.push_back(search.ratio);
        } else if (!startHumidityAirflowSearch(search, thermal, ventilation, node, flows, actualFlow, design)) {
            search.complete = true;
            continue;
        }
        const aircon::operating_point::AirflowPoint solved{
            search.ratio, node.current_pre_temp, node.on, node.aircon_step.humidity_overcool_hold,
            node.aircon_control_state == AirconControlState::CapacityLimited,
            timestep_.humidityFanTrialDone.count(key) != 0};
        // With no reheat, keep the achieved temperature. Resetting a cold room
        // straight to the request can force unrequested heating at lower flow.
        const bool hold = !simultaneous;
        const double requested = node.current_requested_pre_temp;
        const double setpoint = hold
            ? std::clamp(room.current_t, requested-node.max_overcooling, requested) : requested;
        // Only a solved point may carry a capacity-limited state. A different
        // flow has a different coil duty and must establish its own limit.
        updateGrid(search, node, score, room.current_t, moistEnthalpyEnabled_, [&] {
            return prepareRuntimeContext(key, thermal, node, flows);
        });
        const auto next = search.nextPoint(score, solved, {1., setpoint, true, hold}, solvedAlternative, fanSetpoint,
            simultaneous ? std::nullopt : std::optional<double>(requested));
        if (!next) {
            finishSelection();
            continue;
        }
        if (logVerbosity_ > 0) {
            std::ostringstream message;
            message << key << " airflow candidate " << search.ratio << "->" << next->ratio
                << ", room_T=" << room.current_t << ", room_RH=" << rh
                << ", temperature_excess=" << score.temperatureExcess
                << ", effective_T=" << node.current_pre_temp
                << ", state=" << airconControlStateName(node.aircon_control_state)
                << ", hold=" << node.aircon_step.humidity_overcool_hold << ", demand=" << node.aircon_step.humidity_demand
                << ", fan_trial=" << timestep_.humidityFanTrialDone.count(key)
                << ", next_T=" << next->setpoint << ", next_hold=" << next->humidityHold
                << ", restore=" << search.restoring;
            if (score.powerW) message << ", power_W=" << *score.powerW << ", requirements_met=" << score.feasible();
            writeDomainLog(logs, "空調運転点", message.str());
        }
        // Compare simultaneous-control candidates from one common network state.
        if (simultaneous && solvedAlternative && airflowCandidateSnapshot_ && airflowCandidateSnapshot_->key == key) {
            auto& snap = *airflowCandidateSnapshot_;
            snap.network.restore(thermal.getGraph(), ventilation.getGraph());
            timestep_.restoreTrial(snap.trial);
            thermal.syncFlowRatesFromVentilationNetwork(ventilation);
        } else {
            captureAirflowCandidate(thermal, ventilation, key, search.ratio);
        }
        search.ratio = next->ratio;
        timestep_.beginAirflowTrial(key, *next, getAirconKeys());
        timestep_.onOffHold.erase(key);
        applyAirflowPoint(ventilation, node, *next, design);
        return true;
    }
    return false;
}
