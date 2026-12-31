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
    const bool mayCool = currentTemp >= floor - aircon::tol::kTempBandK &&
        !timestep_.humidityFloorBlocked.count(airconKey);
    const auto request = coolingRequest(thermalNetwork, nodeProps, result.on,
        humidityTrial, mayCool, timestep_.humidityFloorBlocked.count(airconKey), flowRates,
        configuredRestartFloorK);
    result.on = request.on();
    // If the OFF network itself requested operation, dropping the fan
    // because mixing met that demand would recreate the same OFF request.
    // Keep solving duty and limits at this speed; a new trial clears the hold.
    if (reheat && aircon::airflow::isDuctCentralModel(nodeProps)) {
        auto& hold = timestep_.onOffHold[airconKey];
        if (!nodeProps.on && result.on) hold.flippedThisTimestep = true;
        if (nodeProps.on && hold.flippedThisTimestep) result.on = true;
    }
    result.stateChanged = result.on != nodeProps.on;
    // A duct started by temperature demand can also satisfy that demand by
    // circulating colder return air. Resolve the same fan/coil trial before
    // deciding to stop; the overcooling floor and physical acceptance remain.
    const bool ductTrial = aircon::airflow::isDuctCentralModel(nodeProps) &&
        ((!nodeProps.on && request.temperature) || heatingNeededW > aircon::tol::kCoilLimitW);
    overcool = result.on && !reheat &&
        (request.humidity || request.numericalTrial || ductTrial);
    // The minimum-process diagnostic uses the whole cooling request;
    // it must not drop a latent-only request just because Qs is small.
    std::optional<double> minProcessKW;
    if (const auto* spec = nodeProps.getAirconSpec()) {
        minProcessKW = spec->getMinProcess("cooling");
    }
    const auto coolingPlan = aircon::onoff::planMinProcessForCoolingDemand(
        request.coolingW(), minProcessKW, nodeProps.aircon_step.aircon_min_process_hold);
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

void AirconController::finalizeOrdinaryMinProcess(
    VertexProperties& nodeProps,
    const aircon::onoff::OnOffPolicy& policy,
    const aircon::onoff::MinProcessPlan& plan,
    bool useRequiredHeat,
    bool decidedOn,
    bool humidityControlEnabled) const {
    if (!decidedOn) {
        nodeProps.aircon_step.aircon_min_process_hold = false;
        return;
    }
    if (useRequiredHeat) {
        nodeProps.aircon_step.aircon_min_process_hold = plan.hold;
    }
    // DUCT の風量は生の設定維持負荷を参照する。最低能力は風量則側で下限として適用。
    // ideal_room_load は理想 Qreq を報告するため上書きしない。
    if (aircon::onoff::shouldOverwriteRequiredHeat(
            policy, plan, humidityControlEnabled,
            aircon::airflow::isDuctCentralModel(nodeProps), decidedOn) &&
        std::isfinite(nodeProps.required_heat_w)) {
        nodeProps.required_heat_w =
            aircon::onoff::signedMinProcessHeatW(plan.modeKey, plan.heatW);
    }
}

void AirconController::applyOnOffControlResult(
    ThermalNetwork& thermalNetwork,
    const std::string& airconKey,
    VertexProperties& nodeProps,
    const AirconControlResult& result,
    double humidityAbsTol,
    bool& allControlled,
    bool* supplyHumidityChanged,
    std::vector<AirconStateProposal>* outProposals) {
    AirconRecomputeReason unitReasons = AirconRecomputeReason::None;
    if (result.stateChanged) {
        allControlled = false;
        nodeProps.on = result.on;
        unitReasons |= AirconRecomputeReason::OnOffChanged;
        if (!nodeProps.on) {
            nodeProps.required_heat_w = std::numeric_limits<double>::quiet_NaN();
        }
        // NOTE:
        // set_node の calc_t を ON/OFF で切り替えると、
        // 熱ソルバ側の「固定温度行（fixed row）」の適用条件（= set_node が未知数）を満たさず、
        // エアコンON直後に未収束/バランス超過になりやすい。
        //
        // setpoint 制御は thermal_solver_linear_direct.cpp の fixed row ロジックで行うため、
        // ここでは set_node.calc_t を変更しない。
    }

    if (!nodeProps.on) {
        nodeProps.aircon_control_state = AirconControlState::Off;
        timestep_.capacityLimitBracket.erase(airconKey);
        nodeProps.aircon_step.humidity_search = {};
        // OFF 中は実効設定を要求値へ戻す（次に ON したときの起点を明確化）
        nodeProps.current_pre_temp = nodeProps.current_requested_pre_temp;
        // OFF 中（遷移直後含む）は吹出湿度を入口へ追従。送風継続時の乾燥空気残留を防ぐ。
        if (aircon::latent::applyPassthroughHumidityToAirconNode(
                thermalNetwork, airconKey, humidityAbsTol)) {
            if (supplyHumidityChanged) *supplyHumidityChanged = true;
            unitReasons |= AirconRecomputeReason::SupplyHumidityChanged;
        }
    } else if (nodeProps.aircon_control_state != AirconControlState::CapacityLimited) {
        nodeProps.aircon_control_state = AirconControlState::SetpointControlled;
        // 能力制限中でなければ実効設定=要求設定
        if (!nodeProps.aircon_step.humidity_overcool_hold) {
            if (aircon::humidity_control::enabled(nodeProps) &&
                std::abs(nodeProps.current_pre_temp-nodeProps.current_requested_pre_temp) > aircon::tol::kSetpointK) {
                allControlled = false;
                unitReasons |= AirconRecomputeReason::CapacitySetpointChanged;
            }
            nodeProps.current_pre_temp = nodeProps.current_requested_pre_temp;
        }
    }

    if (outProposals) {
        auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
        proposal.reasons = unitReasons;
        outProposals->push_back(std::move(proposal));
    }
}
