#include "simulation_error.h"
#include "network/humidity_network.h"
#include "aircon/aircon_controller.h"
#include "aircon/aircon_onoff.h"
#include "aircon/aircon_capacity.h"
#include "aircon/aircon_airflow.h"
#include "aircon/aircon_tolerances.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_humidity_control.h"
#include "aircon/aircon_network_utils.h"
#include "aircon/aircon_saturation.h"

#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "archenv/include/archenv.h"
#include "core/thermal/thermal_moist_air.h"
#include "utils/utils.h"
#include "acmodel/acmodel.h"
#include "acmodel/duct_central_model.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

void AirconController::applyHumidistatOnOffOverride(
    ThermalNetwork& thermalNetwork,
    const std::string& airconKey,
    const VertexProperties& nodeProps,
    AirconControlResult& result,
    double currentTemp,
    double targetTemp,
    double configuredRestartFloorK,
    const FlowRateMap* flowRates,
    bool& overcool, bool& minimum) {
    // A humidity-triggered fan can itself satisfy RH by mixing dry return
    // air. Keep that trial active while solving its cooling/fan-only state;
    // turning it off merely because its own airflow removed the demand
    // would alternate between two different moisture networks forever.
    const bool humidityTrial = nodeProps.on && nodeProps.aircon_step.humidity_overcool_hold;
    const bool reheat = aircon::humidity_control::simultaneous(nodeProps);
    const double floor = targetTemp - nodeProps.max_overcooling;
    // A remote return room can be colder than the controlled room.
    // Use the coil's actual sensible sign, not just the set-room load:
    // maintaining the floor must never introduce unreported heating.
    const double heatingNeededW = flowRates
        ? calculateHeatCapacity(thermalNetwork, "HEATING", nodeProps.in_node, airconKey, *flowRates)
        : std::max(0.0, nodeProps.required_heat_w);
    // The on/off deadband must not authorize reverse coil duty at the floor.
    if (!reheat && nodeProps.on && heatingNeededW > aircon::tol::kCoilLimitW &&
        nodeProps.current_pre_temp <= floor + aircon::tol::kTempBandK) {
        timestep_.humidityFloorBlocked.insert(airconKey);
    }
    // Do not heat an already cold room in humidity-priority mode.
    const bool blocked = timestep_.humidityFloorBlocked.count(airconKey);
    const bool mayCool = !blocked && currentTemp >= floor - aircon::tol::kTempBandK;
    const auto request = coolingRequest(thermalNetwork, nodeProps, result.on,
        humidityTrial, mayCool, blocked, flowRates, configuredRestartFloorK);
    result.on = request.on();
    // If the OFF network itself requested operation, dropping the fan
    // because mixing met that demand would recreate the same OFF request.
    // Keep solving duty and limits at this speed; a new trial clears the hold.
    const bool duct = aircon::airflow::isDuctCentralModel(nodeProps);
    if (reheat && duct) {
        auto& hold = timestep_.onOffHold[airconKey];
        if (!nodeProps.on && result.on) hold.flippedThisTimestep = true;
        if (nodeProps.on && hold.flippedThisTimestep) result.on = true;
    }
    // A duct started by temperature demand can also satisfy that demand by
    // circulating colder return air. Resolve the same fan/coil trial before
    // deciding to stop; the overcooling floor and physical acceptance remain.
    const bool ductTrial = duct &&
        ((!nodeProps.on && request.temperature) || heatingNeededW > aircon::tol::kCoilLimitW);
    overcool = result.on && !reheat &&
        (request.humidity || request.numericalTrial || ductTrial);
    // The minimum-process diagnostic uses the whole cooling request;
    // it must not drop a latent-only request just because Qs is small.
    const auto* spec = nodeProps.getAirconSpec();
    const auto coolingPlan = aircon::onoff::planMinProcessForCoolingDemand(
        request.coolingW(), spec ? spec->getMinProcess("cooling") : std::nullopt,
        nodeProps.aircon_step.aircon_min_process_hold);
    minimum = result.on && coolingPlan.hold;
    result.logMessage = nodeProps.key + (result.on ? " humidistat: ON" : " humidistat: OFF") +
        (request.blocked ? " (overcooling floor requires heating)" : "");
    if (logVerbosity_ >= 2) {
        std::ostringstream detail;
        detail << std::setprecision(10)
            << " was_on=" << nodeProps.on << " T_room=" << currentTemp
            << " T_floor=" << floor << " T_eff=" << nodeProps.current_pre_temp
            << " Qreq=" << nodeProps.required_heat_w << " Q_heating=" << heatingNeededW
            << " T_request=" << request.temperature << " X_request=" << request.humidity
            << " humidity_hold=" << humidityTrial << " may_cool=" << mayCool
            << " reheat=" << request.reheat << " blocked=" << request.blocked;
        result.logMessage += detail.str();
    }
}

AirconRecomputeReason AirconController::applyOnOffControlResult(
    ThermalNetwork& network, const std::string& key, VertexProperties& unit,
    const AirconControlResult& result, double humidityAbsTol) {
    using Reason = AirconRecomputeReason;
    auto reasons = Reason::None;
    if (result.stateChanged()) {
        unit.on = result.on;
        reasons = Reason::OnOffChanged;
        if (!unit.on) unit.required_heat_w = std::numeric_limits<double>::quiet_NaN();
    }
    if (!unit.on) {
        unit.aircon_control_state = AirconControlState::Off;
        timestep_.capacityLimitBracket.erase(key);
        unit.aircon_step.humidity_search = {};
        unit.current_pre_temp = unit.current_requested_pre_temp;
        if (aircon::latent::applyPassthroughHumidityToAirconNode(network, key, humidityAbsTol))
            reasons |= Reason::SupplyHumidityChanged;
    } else if (unit.aircon_control_state != AirconControlState::CapacityLimited) {
        const double previous = unit.current_pre_temp;
        aircon::capacity::restoreSetpointControl(unit);
        if (aircon::humidity_control::enabled(unit) &&
            std::abs(previous - unit.current_pre_temp) > aircon::tol::kSetpointK)
            reasons |= Reason::CapacitySetpointChanged;
    }
    return reasons;
}
