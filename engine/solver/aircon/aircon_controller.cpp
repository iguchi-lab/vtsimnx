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

#include <boost/graph/adjacency_list.hpp>
#include <boost/range/iterator_range.hpp>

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

namespace {
constexpr double kAirDensity = archenv::DENSITY_DRY_AIR;         // [kg/m^3]
constexpr double kAirSpecificHeat = archenv::SPECIFIC_HEAT_AIR;   // [J/(kg·K)]

// 能力上限のはさみ打ち初期幅 [K]。ρcpV の床と幅の上下限を共通化する。
double capacitySearchWidthK(double heatDeltaW, double airFlowM3s) {
    const double denom = std::max(
        aircon::tol::kHeatDenom,
        archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR * airFlowM3s);
    return std::clamp(2.0 * std::abs(heatDeltaW) / denom, 0.005, 0.25);
}

void logLatentBoundary(std::ostream& logs, const char* stage, const std::string& key,
                       const AirconValidationData& data, const aircon::latent::LatentProcessResult& loads,
                       const VertexProperties& node, double flow, double oldX, bool changed) {
    std::ostringstream out;
    out << std::setprecision(10) << "latent_boundary stage=" << stage << " key=" << key
        << " mode=" << node.current_mode << " regime=" << loads.regime
        << " T_in=" << data.indoorTemp << " T_supply=" << data.airconTemp
        << " x_in=" << data.indoorX << " x_old=" << oldX << " x_new=" << loads.supplyX
        << " pre_rh=";
    // NaN is the documented sentinel for an omitted RH setpoint, not a failed solve.
    if (std::isnan(node.current_pre_rh)) out << "unset";
    else out << node.current_pre_rh;
    out << " flow=" << flow
        << " T_coil=" << loads.coilTemp << " x_coil=" << loads.coilX
        << " BF_operating=" << loads.effectiveBypassFactor
        << " sensible_W=" << loads.sensibleHeatCapacity << " latent_W=" << loads.latentHeatCapacity
        << " saturation_limited=" << loads.saturationLimited
        << " RH_supply=" << loads.supplyRhPercent
        << " removal_kg_s=" << loads.condensationRateKgPerS
        << " recompute=" << changed;
    writeDomainLog(logs, "空調診断", out.str());
}

inline double clampHeatCapacity(double value) {
    if (!std::isfinite(value)) {
        return 0.0;
    }
    return value;
}

} // namespace

AirconController::~AirconController() = default;

void AirconController::initializeModels(ThermalNetwork& thermalNetwork,
                                        std::ostream& logs,
                                        int logVerbosity) {
    logVerbosity_ = logVerbosity;
    airconModels.clear();
    airconKeysCacheInitialized_ = false;
    airconKeysOrdered_.clear();
    warm_.lastAppliedMode.clear();
    clearCouplingWarmStart();
    resetTimestepControlSearches();

    // acmodel側のログ設定
    acmodel::setLogger([&logs](const std::string& message) {
        // acmodel::log 側で [acmodel] プレフィックスを付けるため、ここでは付けない
        writeDomainLog(logs, "空調", message);
    });
    acmodel::setLogVerbosity(logVerbosity_);

    const auto& graph = thermalNetwork.getGraph();
    auto vertices = boost::vertices(graph);
    int initialized = 0;

    for (auto vertex : boost::make_iterator_range(vertices)) {
        const auto& node = graph[vertex];
        if (node.type != "aircon") {
            continue;
        }
        // 制御対象キーはモデル有無に関わらず全 aircon を登録する
        airconKeysOrdered_.push_back(node.key);

        if (humidityControlMode(node.control_mode) || aircon::humidity_control::idealRoomLoad(node)) {
            const char* kind =
                aircon::humidity_control::idealRoomLoad(node) ? "ideal_room_load" : "Humidistat";
            if (node.set_node.empty()) {
                throw std::runtime_error(std::string(kind) + " requires set_node: " + node.key);
            }
            const auto& room = thermalNetwork.getNode(node.set_node);
            if (!room.calc_x || !room.calc_t) {
                throw std::runtime_error(std::string(kind) +
                                         " set room requires calc_x and calc_t: " + node.key);
            }
        }

        if (node.model == "IDEAL") {
            writeDomainLog(logs, "空調", "IDEAL モード（モデルなし）: " + node.key);
            continue;
        }
        if (node.ac_spec.empty()) {
            throw std::runtime_error(
                "aircon model init failed: ac_spec missing for key=" + node.key +
                " (use model=IDEAL for intentional model-less aircon)");
        }
        try {
            auto model = acmodel::AirconModelFactory::createModel(node.model, node.ac_spec);
            airconModels[node.key] = std::move(model);
            ++initialized;
            writeDomainLog(logs, "空調",
                     "モデル初期化完了: " + node.key +
                         " (タイプ: " + node.model + ")");
            // verbosity=1 でも、初期化の「最終サマリ（係数等）」だけは出す
            // （詳細ログは acmodel::setLogVerbosity により verbosity>=2 のときのみ）
            if (auto* m = getModel(node.key)) {
                const std::string s = m->getInitializationSummary();
                if (!s.empty()) {
                    // 初期化サマリは acmodel 側のログではないため、プレフィックスをここで付けて統一する
                    writeDomainLog(logs, "空調", std::string("　　[acmodel] ") + s);
                }
            }
        } catch (const std::exception& e) {
            throw std::runtime_error(
                "aircon model init failed: key=" + node.key + " - " + e.what());
        }
    }
    std::sort(airconKeysOrdered_.begin(), airconKeysOrdered_.end());
    airconKeysCacheInitialized_ = true;

    // 同一 set_node を複数空調が制御すると fixed-row が頂点順依存になるため禁止する
    {
        std::unordered_map<std::string, std::string> setNodeOwner;
        for (auto vertex : boost::make_iterator_range(vertices)) {
            const auto& node = graph[vertex];
            if (node.type != "aircon" || node.set_node.empty()) {
                continue;
            }
            auto it = setNodeOwner.find(node.set_node);
            if (it != setNodeOwner.end()) {
                throw std::runtime_error(
                    "multiple aircons control the same set_node '" + node.set_node +
                    "': '" + it->second + "' and '" + node.key + "'");
            }
            setNodeOwner.emplace(node.set_node, node.key);
        }
    }

    writeDomainLog(logs, "空調", "モデル初期化総数: " + std::to_string(initialized) + "台");
}

void AirconController::registerModelForTesting(const std::string& airconKey,
                                               std::unique_ptr<acmodel::AirconSpec> model) {
    airconModels[airconKey] = std::move(model);
    if (std::find(airconKeysOrdered_.begin(), airconKeysOrdered_.end(), airconKey) ==
        airconKeysOrdered_.end()) {
        airconKeysOrdered_.push_back(airconKey);
        std::sort(airconKeysOrdered_.begin(), airconKeysOrdered_.end());
    }
    airconKeysCacheInitialized_ = true;
}

void AirconController::clearModelsForTesting() {
    airconModels.clear();
    airconKeysCacheInitialized_ = true;
    airconKeysOrdered_.clear();
    warm_.lastAppliedMode.clear();
    clearCouplingWarmStart();
    resetTimestepControlSearches();
}

acmodel::AirconSpec* AirconController::getModel(const std::string& airconKey) const {
    auto it = airconModels.find(airconKey);
    if (it == airconModels.end()) {
        return nullptr;
    }
    return it->second.get();
}

double AirconController::calculateHeatCapacity(ThermalNetwork& thermalNetwork,
                                               const std::string& mode,
                                               const std::string& inNode,
                                               const std::string& airconNode,
                                               const FlowRateMap& flowRates) const {
    if (inNode.empty()) {
        return 0.0;
    }

    double inletTemp = 0.0;
    double outletTemp = 0.0;
    if (!aircon::network_utils::tryGetTempFromThermalNetwork(thermalNetwork, inNode, inletTemp) ||
        !aircon::network_utils::tryGetTempFromThermalNetwork(thermalNetwork, airconNode, outletTemp)) {
        return 0.0;
    }

    double flowRate = aircon::network_utils::getAirconProcessFlowRate(flowRates, inNode, airconNode);
    if (std::abs(flowRate) <= std::numeric_limits<double>::epsilon()) {
        return 0.0;
    }

    // 処理熱量は「暖房/冷房どちらでも +W（大きさ）」として扱う。
    // - heating: 出口(吹出) > 入口 のときのみ加熱。出口 <= 入口なら 0（加熱していない）。
    // - cooling: 入口 > 出口 のときのみ除熱。入口 <= 出口なら 0。
    // モードと逆の向きの温度差は 0 とする。abs のみで正にするのは、熱ソルバが極端な設定で
    // 出口温度が暴れたときに巨大な処理熱量にならないようにするため。
    double deltaT = 0.0;
    if (isHeating(parseOperationModeOrDefaultCooling(mode))) {
        deltaT = outletTemp - inletTemp;
        if (deltaT <= 0.0) return 0.0;
    } else {
        deltaT = inletTemp - outletTemp;
        if (deltaT <= 0.0) return 0.0;
    }
    double heatCapacity = kAirDensity * kAirSpecificHeat * std::abs(flowRate) * deltaT;
    return clampHeatCapacity(heatCapacity);
}

double AirconController::calculateSignedProcessedHeat(ThermalNetwork& thermalNetwork,
                                                      const std::string& inNode,
                                                      const std::string& airconNode,
                                                      const FlowRateMap& flowRates) const {
    if (inNode.empty() || airconNode.empty()) {
        return 0.0;
    }
    double inletTemp = 0.0;
    double outletTemp = 0.0;
    if (!aircon::network_utils::tryGetTempFromThermalNetwork(thermalNetwork, inNode, inletTemp) ||
        !aircon::network_utils::tryGetTempFromThermalNetwork(thermalNetwork, airconNode, outletTemp)) {
        return 0.0;
    }
    const double flowRate =
        aircon::network_utils::getAirconProcessFlowRate(flowRates, inNode, airconNode);
    const double xIn = aircon::network_utils::getAbsoluteHumidityFromNode(thermalNetwork, inNode);
    const double xOut = aircon::network_utils::getAbsoluteHumidityFromNode(thermalNetwork, airconNode);
    return thermal_moist_air::signedProcessedHeatW(
        inletTemp, xIn, outletTemp, xOut, flowRate, moistEnthalpyEnabled_);
}

AirconValidationData AirconController::validateAirconData(const std::string& airconKey,
                                                          ThermalNetwork& thermalNetwork,
                                                          const VertexProperties& nodeProps) const {
    AirconValidationData data{};
    auto getTemp = [&](const std::string& nodeName, const char* label) -> double {
        if (nodeName.empty()) {
            throw std::runtime_error(std::string(label) + " が設定されていません (" + airconKey + ")");
        }
        double t = 0.0;
        if (!aircon::network_utils::tryGetTempFromThermalNetwork(thermalNetwork, nodeName, t)) {
            throw std::runtime_error(std::string(label) + " '" + nodeName + "' の温度が見つかりません");
        }
        return t;
    };

    data.outdoorTemp = getTemp(nodeProps.outside_node, "outside_node");
    data.indoorTemp = getTemp(nodeProps.in_node, "in_node");
    data.airconTemp = getTemp(nodeProps.key, "aircon_node");
    // 設定温度は set_node の現在温度ではなく、実効設定温度 current_pre_temp を使う。
    // （要求設定は current_requested_pre_temp。能力制限時は両者が異なる）
    if (std::isfinite(nodeProps.current_pre_temp)) {
        data.setTemp = nodeProps.current_pre_temp;
    } else if (!nodeProps.set_node.empty()) {
        data.setTemp = getTemp(nodeProps.set_node, "set_node");
    } else {
        data.setTemp = data.indoorTemp;
    }

    // 湿度（絶対湿度）: thermalNetwork の current_x を参照する
    data.outdoorX = aircon::network_utils::getAbsoluteHumidityFromNode(thermalNetwork, nodeProps.outside_node);
    data.indoorX = aircon::network_utils::getAbsoluteHumidityFromNode(thermalNetwork, nodeProps.in_node);
    return data;
}

AirconController::RuntimeContext AirconController::prepareRuntimeContext(
    const std::string& airconKey,
    ThermalNetwork& thermalNetwork,
    const VertexProperties& nodeProps,
    const FlowRateMap& flowRates) const {
    RuntimeContext context{};
    context.validData = validateAirconData(airconKey, thermalNetwork, nodeProps);
    context.airFlowRate = aircon::network_utils::getAirconProcessFlowRate(
        flowRates, nodeProps.in_node, nodeProps.key);

    context.operationMode = resolveOperationModeForRuntime(
        nodeProps.current_mode, context.validData.indoorTemp, context.validData.airconTemp);
    if (context.operationMode == OperationMode::Cooling) {
        for (const auto& outlet : aircon::network_utils::passiveSupplyOutletConstraints(thermalNetwork, nodeProps))
            context.validData.additionalSupplyXUpperBound = std::min(
                context.validData.additionalSupplyXUpperBound, outlet.supplyXUpperBound);
    }
    context.heatCapacity = calculateHeatCapacity(thermalNetwork, modeKey(context.operationMode),
                                                 nodeProps.in_node, nodeProps.key, flowRates);
    return context;
}

void AirconController::syncHumidityBoundariesBeforeSolve(ThermalNetwork& thermalNetwork) const {
    // Pass-through humidity is solved with the room, never copied from its
    // previous iterate. Only clear the obsolete condensation diagnostic here.
    for (const auto& airconKey : getAirconKeys()) {
        auto& node = thermalNetwork.getNode(airconKey);
        if (airconHumidityPassthrough(node)) {
            node.aircon_moisture_removal_kg_s = 0.0;
        }
    }
}

void AirconController::prepareAirflowForSolve(ThermalNetwork& thermalNetwork,
                                              VentilationNetwork& ventNetwork) const {
    const auto flows = ventNetwork.collectFlowRateMap();
    for (const auto& key : getAirconKeys()) {
        auto& node = thermalNetwork.getNode(key);
        if (!aircon::airflow::isDuctCentralModel(node)) continue;
        const bool humidistat = aircon::humidity_control::enabled(node);
        if (!humidistat) warm_.humidityAirflowWarmRatio.erase(key);
        const double current = aircon::network_utils::getAirconProcessFlowRate(flows, node.in_node, key);
        if (humidistat && node.on && !timestep_.disableHumidityWarmStart &&
            warm_.humidityAirflowWarmRatio.count(key)) {
            auto& search = timestep_.humidityAirflowSearch[key];
            if (!search.initialized && !search.seededFromPrevious) {
                if (!airflowCandidateSnapshot_) {
                    captureAirflowCandidate(thermalNetwork, ventNetwork, key, 1.0);
                    airflowCandidateSnapshot_->initialWarmStart = true;
                }
                search.seededFromPrevious = true;
                search.ratio = warm_.humidityAirflowWarmRatio.at(key);
                const double roomT = aircon::network_utils::getControlledRoomTemperature(thermalNetwork, node);
                node.current_pre_temp = aircon::humidity_control::simultaneous(node)
                    ? node.current_requested_pre_temp
                    : std::max(roomT, node.current_requested_pre_temp-node.max_overcooling);
                // A previous operating point is only a numerical initial guess.
                // Today's humidity request must establish its own on/hold state;
                // otherwise a dry hour would keep yesterday's fan trial alive.
                node.aircon_step.humidity_overcool_hold = false;
                node.aircon_control_state = node.current_pre_temp > node.current_requested_pre_temp+aircon::tol::kSetpointK
                    ? AirconControlState::CapacityLimited : AirconControlState::SetpointControlled;
                const double target = search.ratio * node.ac_spec["V_inner"]["cooling"]["dsgn"].get<double>();
                aircon::airflow::applyDuctCentralTargetFlow(
                    ventNetwork, node, OperationMode::Cooling, target,
                    aircon::airflow::kCandidateFlowTolM3s, aircon::airflow::kCandidateFlowTolM3s);
                continue;
            }
        }
        const auto trial = timestep_.humidityAirflowSearch.find(key);
        const bool initialHumidityPoint = humidistat &&
            (trial == timestep_.humidityAirflowSearch.end() ||
             (!trial->second.initialized && !trial->second.seededFromPrevious));
        // Without a validated preceding point, use canonical full flow.
        // A warm start pairs its flow with the previous room temperature,
        // never the warmer reset requested setpoint that can imply heating.
        if (node.on && std::abs(current) > aircon::airflow::kExistingFlowSkipM3s && !initialHumidityPoint) continue;
        const auto mode = aircon::network_utils::fanMode(node);
        double target = node.vol_zero;
        if (node.on) {
            std::string source;
            const auto qmax = aircon::capacity::resolveMaxHeatCapacity(node, mode, source);
            if (!qmax) continue;
            const auto flow = aircon::airflow::computeTargetFlowFromProcessedHeat(node, mode, *qmax, target, 0.0);
            if (!flow) continue;
            target = *flow;
            if (aircon::humidity_control::enabled(node) && trial != timestep_.humidityAirflowSearch.end() &&
                (trial->second.initialized || trial->second.seededFromPrevious))
                target = trial->second.ratio * node.ac_spec["V_inner"]["cooling"]["dsgn"].get<double>();
        }
        aircon::airflow::applyDuctCentralTargetFlow(ventNetwork, node, mode, target,
            aircon::airflow::kFanRatioTol, aircon::airflow::kCircuitFlowTolM3s);
    }
}

bool AirconController::controlAllAircons(ThermalNetwork& thermalNetwork,
                                         double tolerance,
                                         std::ostream& logFile,
                                         bool* supplyHumidityChanged,
                                         double humidityAbsTol,
                                         std::vector<AirconStateProposal>* outProposals,
                                         const FlowRateMap* flowRates,
                                         double restartBandFloorK,
                                         std::optional<double> heatingRestartBandK) const {
    bool allControlled = true;
    const double configuredFloorK = std::max(0.0, restartBandFloorK);

    for (const auto& airconKey : getAirconKeys()) {
        auto& nodeProps = thermalNetwork.getNode(airconKey);
        const double floorK = aircon::onoff::usesOrdinaryHeatingRestartBand(
            nodeProps.current_mode, nodeProps.control_mode)
            ? heatingRestartBandK.value_or(configuredFloorK) : configuredFloorK;
        const auto policy = aircon::onoff::OnOffPolicy::make(
            aircon::humidity_control::idealRoomLoad(nodeProps), tolerance, floorK);
        const double currentTemp =
            aircon::network_utils::getControlledRoomTemperature(thermalNetwork, nodeProps);
        const double targetTemp = nodeProps.current_requested_pre_temp;

        std::optional<double> processFlow;
        if (policy.trustUsesProcessFlow && flowRates && !nodeProps.in_node.empty()) {
            processFlow = aircon::network_utils::getAirconProcessFlowRate(
                *flowRates, nodeProps.in_node, nodeProps.key);
        }
        const auto trust = aircon::onoff::buildRequiredHeatTrust(
            currentTemp,
            nodeProps.current_pre_temp,
            nodeProps.current_requested_pre_temp,
            policy.trustBandK,
            nodeProps.aircon_control_state == AirconControlState::CapacityLimited,
            processFlow);
        const bool useRequiredHeat =
            aircon::onoff::shouldUseRequiredHeat(nodeProps.on, nodeProps.required_heat_w, trust);

        std::optional<double> minProcessKW;
        if (const auto* spec = nodeProps.getAirconSpec()) {
            const char* minMode = aircon::onoff::minCapacityModeKey(
                nodeProps.current_mode, nodeProps.required_heat_w);
            minProcessKW = spec->getMinProcess(minMode);
        }
        const auto minPlan = useRequiredHeat
            ? aircon::onoff::planMinProcess(policy, nodeProps.current_mode,
                                            nodeProps.required_heat_w, minProcessKW,
                                            nodeProps.aircon_step.aircon_min_process_hold)
            : aircon::onoff::MinProcessPlan{};

        auto result = controlAircon(nodeProps, currentTemp, targetTemp, tolerance, logFile,
                                    useRequiredHeat, nodeProps.required_heat_w,
                                    aircon::onoff::kLoadDeadbandW, policy.restartBandFloorK);

        const bool humidityEnabled = aircon::humidity_control::enabled(nodeProps);
        if (humidityEnabled) {
            applyHumidistatOnOffOverride(thermalNetwork, airconKey, nodeProps, result,
                                         currentTemp, targetTemp, configuredFloorK, flowRates);
        }

        const bool wasOn = nodeProps.on;
        // 湿度優先は過冷却床ロックアウトとファンのみ運転を持つ。温度の
        // onoff_hold で上書きすると、停止判定やドライ還気混合が崩れる。
        if (!humidityEnabled && nodeProps.current_mode != AirconRequestedMode::Off) {
            const auto held = aircon::onoff::holdOscillatingOnOff(
                result.on, wasOn, timestep_.onOffHold[airconKey]);
            result.on = held.shouldBeOn;
            result.stateChanged = result.on != wasOn;
            if (held.held) {
                result.logMessage += " (onoff_hold)";
            }
        }
        if (!humidityEnabled) {
            finalizeOrdinaryMinProcess(nodeProps, policy, minPlan, useRequiredHeat, result.on,
                                       false);
        }

        writeDomainLog(logFile, "空調", result.logMessage);
        applyOnOffControlResult(thermalNetwork, airconKey, nodeProps, result, humidityAbsTol,
                                allControlled, supplyHumidityChanged, outProposals);
        if (!humidityEnabled) {
            aircon::onoff::commitOnOffHold(wasOn, nodeProps.on, timestep_.onOffHold[airconKey]);
        }
    }

    return allControlled;
}

void AirconController::applyHumidistatOnOffOverride(
    ThermalNetwork& thermalNetwork,
    const std::string& airconKey,
    VertexProperties& nodeProps,
    AirconControlResult& result,
    double currentTemp,
    double targetTemp,
    double configuredRestartFloorK,
    const FlowRateMap* flowRates) const {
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
    if (!reheat && nodeProps.on && heatingNeededW > aircon::onoff::kLoadDeadbandW &&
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
    result.stateChanged = result.on != nodeProps.on;
    nodeProps.aircon_step.humidity_overcool_hold = result.on && !reheat &&
        (request.humidity || request.numericalTrial);
    // The minimum-process diagnostic uses the whole cooling request;
    // it must not drop a latent-only request just because Qs is small.
    std::optional<double> minProcessKW;
    if (const auto* spec = nodeProps.getAirconSpec()) {
        minProcessKW = spec->getMinProcess("cooling");
    }
    const auto coolingPlan = aircon::onoff::planMinProcessForCoolingDemand(
        request.coolingW(), minProcessKW, nodeProps.aircon_step.aircon_min_process_hold);
    nodeProps.aircon_step.aircon_min_process_hold = result.on && coolingPlan.hold;
    result.logMessage = nodeProps.key + (result.on ? " humidistat: ON" : " humidistat: OFF") +
        (request.blocked ? " (overcooling floor requires heating)" : "");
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
    std::vector<AirconStateProposal>* outProposals) const {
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
        nodeProps.aircon_step.humidity_search_low = nodeProps.aircon_step.humidity_search_high =
            std::numeric_limits<double>::quiet_NaN();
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
        if (!nodeProps.aircon_step.humidity_overcool_hold)
            nodeProps.current_pre_temp = nodeProps.current_requested_pre_temp;
    }

    if (outProposals) {
        auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
        proposal.reasons = unitReasons;
        outProposals->push_back(std::move(proposal));
    }
}

bool AirconController::acceptedHumidityConverged(ThermalNetwork& thermalNetwork,
                                                  const FlowRateMap& flowRates,
                                                  double humidityAbsTol,
                                                  std::ostream& logs) const {
    for (const auto& key : getAirconKeys()) {
        const auto& node = thermalNetwork.getNode(key);
        if (!node.on) continue;
        if (aircon::humidity_control::idealRoomLoad(node)) continue;
        const auto context = prepareRuntimeContext(key, thermalNetwork, node, flowRates);
        if (context.operationMode != OperationMode::Cooling) continue;
        const auto loads = aircon::latent::estimateLatentProcess(
            context.validData, context.operationMode, context.heatCapacity,
            context.airFlowRate, node, moistEnthalpyEnabled_);
        if (!aircon::latent::unsaturatedBeforeAndAfterSerialization(node.current_t, node.current_x) ||
            ((loads.condensationRateKgPerS > 0.0) &&
             aircon::latent::supplyHumidityNeedsUpdate(node, loads, humidityAbsTol))) {
            writeDomainLog(logs, "受入検査", "空調吹出湿度未達: aircon=" + key);
            return false;
        }
        for (const auto& outletKey : aircon::network_utils::supplyOutletKeys(thermalNetwork, node)) {
            const auto& discharge = thermalNetwork.getNode(outletKey);
            if (!aircon::latent::unsaturatedBeforeAndAfterSerialization(
                    discharge.current_t, discharge.current_x)) {
                std::ostringstream detail;
                detail << std::setprecision(17) << "空調出口湿度未達: outlet=" << outletKey
                       << ", x=" << discharge.current_x << ", T=" << discharge.current_t
                       << ", supply_x=" << node.current_x;
                writeDomainLog(logs, "受入検査", detail.str());
                return false;
            }
        }
    }
    return true;
}

void AirconController::validateAcceptedCapacity(ThermalNetwork& thermalNetwork,
                                                const FlowRateMap& flowRates) const {
    for (const auto& key : getAirconKeys()) {
        const auto& node = thermalNetwork.getNode(key);
        if (!node.on) continue;
        if (aircon::humidity_control::idealRoomLoad(node)) continue;
        const auto context = prepareRuntimeContext(key, thermalNetwork, node, flowRates);
        const auto loads = aircon::latent::estimateLatentProcess(
            context.validData, context.operationMode, context.heatCapacity,
            context.airFlowRate, node, moistEnthalpyEnabled_);
        const double total = aircon::latent::totalHeatCapacity(loads);
        std::string source;
        const auto maximum = aircon::capacity::resolveMaxHeatCapacity(node, context.operationMode, source);
        if (!std::isfinite(total) ||
            (maximum && aircon::capacity::capacityExceedsLimit(total, *maximum))) {
            throw simulation::Error(simulation::ErrorCode::CapacityConstraintUnresolved,
                "Accepted-state capacity constraint failed: aircon=" + key +
                ", Q=" + std::to_string(total) + ", Qmax=" +
                (maximum ? std::to_string(*maximum) : "unset"));
        }
        if ((aircon::humidity_control::enabled(node) || aircon::latent::usesPhysicalCoil(node)) &&
            context.operationMode == OperationMode::Cooling && loads.sensibleHeatCapacity > 1.0 &&
            context.validData.indoorTemp > node.min_coil_temperature &&
            loads.coilTemp < node.min_coil_temperature - aircon::tol::kTempSearchK) {
            throw simulation::Error(simulation::ErrorCode::CapacityConstraintUnresolved,
                "Accepted-state coil temperature below limit: aircon=" + key);
        }
    }
}

bool AirconController::advanceHumidityOvercoolSearch(const std::string& airconKey,
                                                     VertexProperties& nodeProps,
                                                     const RuntimeContext& context,
                                                     std::ostream& logs,
                                                     std::vector<AirconStateProposal>* outProposals) const {
    const bool searchHumidity = aircon::humidity_control::enabled(nodeProps) &&
        nodeProps.aircon_step.humidity_overcool_hold &&
        nodeProps.aircon_control_state != AirconControlState::CapacityLimited &&
        context.airFlowRate > aircon::tol::kHasFlowM3s &&
        std::isfinite(nodeProps.aircon_step.humidity_supply_request);
    if (!searchHumidity) return false;
    const double requested = nodeProps.current_requested_pre_temp;
    const double floor = requested - nodeProps.max_overcooling;
    if (!std::isfinite(nodeProps.aircon_step.humidity_search_low)) {
        nodeProps.aircon_step.humidity_search_error_low = nodeProps.aircon_step.humidity_search_error_high =
            std::numeric_limits<double>::quiet_NaN();
        nodeProps.aircon_step.humidity_search_low = floor;
        nodeProps.aircon_step.humidity_search_high = requested;
    }
    const double old = nodeProps.current_pre_temp;
    const double fanOnlyError = context.validData.airconTemp - context.validData.indoorTemp;
    if (!timestep_.humidityFanTrialDone.count(airconKey) &&
        (std::abs(fanOnlyError) <= aircon::tol::kTempBandK ||
         (old >= requested - aircon::tol::kTempBandK && fanOnlyError < 0.0))) {
        timestep_.humidityFanTrialDone.insert(airconKey);
        nodeProps.aircon_step.humidity_search_error_low = nodeProps.aircon_step.humidity_search_error_high =
            std::numeric_limits<double>::quiet_NaN();
        nodeProps.aircon_step.humidity_search_low = floor;
        nodeProps.aircon_step.humidity_search_high = old;
    }
    const double desiredCoil = timestep_.humidityFanTrialDone.count(airconKey) && nodeProps.aircon_step.humidity_demand
        ? aircon::latent::humidityRequestedOutletTemperature(
            context.validData, nodeProps, context.airFlowRate, moistEnthalpyEnabled_)
        : context.validData.indoorTemp;
    // Without reheat the coil cannot warm the return air. When
    // mixing alone satisfies RH, search for T_out == T_in (fan
    // only), subject to the same room overcooling bound.
    const double error = context.validData.airconTemp - desiredCoil;
    if (timestep_.humiditySearchRebase.erase(airconKey)) {
        // Another capacity root moved the response. Its old RH
        // bracket is no longer a bracket for the current network.
        const double span = nodeProps.aircon_step.humidity_search_high-nodeProps.aircon_step.humidity_search_low;
        const double slope = span > aircon::tol::kBracketSpanK
            ? (nodeProps.aircon_step.humidity_search_error_high-nodeProps.aircon_step.humidity_search_error_low)/span
            : std::numeric_limits<double>::quiet_NaN();
        const double width = std::max(aircon::tol::kTempSearchK, 2.0*std::abs(error) /
            (std::isfinite(slope) && slope > 0.0 ? slope : 1.0));
        nodeProps.aircon_step.humidity_search_low = error > 0.0 ? std::max(floor, old-width) : old;
        nodeProps.aircon_step.humidity_search_high = error > 0.0 ? old : std::min(requested, old+width);
        nodeProps.aircon_step.humidity_search_error_low = nodeProps.aircon_step.humidity_search_error_high =
            std::numeric_limits<double>::quiet_NaN();
    }
    double next = old;
    if (std::abs(error) > aircon::tol::kTempBandK) {
        if (error > 0.0) {
            nodeProps.aircon_step.humidity_search_high = old;
            nodeProps.aircon_step.humidity_search_error_high = error;
            next = (old + nodeProps.aircon_step.humidity_search_low) / 2.0;
        } else {
            nodeProps.aircon_step.humidity_search_low = old;
            nodeProps.aircon_step.humidity_search_error_low = error;
            next = (old + nodeProps.aircon_step.humidity_search_high) / 2.0;
        }
        if (nodeProps.aircon_step.humidity_search_error_low < 0.0 && nodeProps.aircon_step.humidity_search_error_high > 0.0) {
            const double fraction = std::clamp(-nodeProps.aircon_step.humidity_search_error_low /
                (nodeProps.aircon_step.humidity_search_error_high-nodeProps.aircon_step.humidity_search_error_low), 0.1, 0.9);
            next = nodeProps.aircon_step.humidity_search_low + fraction *
                (nodeProps.aircon_step.humidity_search_high-nodeProps.aircon_step.humidity_search_low);
        }
        if (error > 0.0 && old-floor < aircon::tol::kTempBandK) next = floor;
    }
    // A small trial step is not success when coupling moved the
    // root. Check after narrowing/interpolation, then reopen locally.
    if (std::abs(next-old) <= aircon::tol::kSetpointK && std::abs(error) > aircon::tol::kTempSearchK &&
        ((error > 0.0 && old > floor+aircon::tol::kTempBandK) ||
         (error < 0.0 && old < requested-aircon::tol::kTempBandK))) {
        nodeProps.aircon_step.humidity_search_error_low = nodeProps.aircon_step.humidity_search_error_high =
            std::numeric_limits<double>::quiet_NaN();
        const double width = std::max(aircon::tol::kTempSearchK, 2.0*std::abs(error));
        nodeProps.aircon_step.humidity_search_low = error > 0.0 ? std::max(floor, old-width) : old;
        nodeProps.aircon_step.humidity_search_high = error > 0.0 ? old : std::min(requested, old+width);
        next = 0.5*(nodeProps.aircon_step.humidity_search_low+nodeProps.aircon_step.humidity_search_high);
    }
    if (!timestep_.humidityFanTrialDone.count(airconKey) && nodeProps.aircon_step.humidity_demand &&
        std::abs(next-old) <= aircon::tol::kSetpointK && std::abs(fanOnlyError) <= aircon::tol::kTempSearchK) {
        // A settled fan-only root is an intermediate phase when
        // humidity is still demanded. The room-step stopping band
        // can be reached before the stricter fan-error trigger
        // above; never accept that intermediate phase as final.
        timestep_.humidityFanTrialDone.insert(airconKey);
        nodeProps.aircon_step.humidity_search_low = floor;
        nodeProps.aircon_step.humidity_search_high = std::clamp(old, floor, requested);
        nodeProps.aircon_step.humidity_search_error_low = nodeProps.aircon_step.humidity_search_error_high =
            std::numeric_limits<double>::quiet_NaN();
        return true;
    }
    if (logVerbosity_ >= 2) {
        std::ostringstream searchLog;
        searchLog << airconKey << " humidity search: room=" << old << "->" << next
            << ", coil_error=" << error << ", target_coil=" << desiredCoil
            << ", supply_request=" << nodeProps.aircon_step.humidity_supply_request
            << ", bracket=[" << nodeProps.aircon_step.humidity_search_low << "," << nodeProps.aircon_step.humidity_search_high << "]";
        writeDomainLog(logs, "空調", searchLog.str());
    }
    if (std::abs(next - old) > aircon::tol::kSetpointK) {
        nodeProps.current_pre_temp = next;
        if (outProposals) {
            auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
            proposal.reasons = AirconRecomputeReason::CapacitySetpointChanged;
            outProposals->push_back(std::move(proposal));
        }
        return true;
    }
    return false;
}

bool AirconController::applySupplyHumidityBoundary(ThermalNetwork& thermalNetwork,
                                                   const std::string& airconKey,
                                                   VertexProperties& nodeProps,
                                                   const RuntimeContext& context,
                                                   const aircon::latent::LatentProcessResult& loads,
                                                   double xTol,
                                                   std::ostream& logs,
                                                   bool* supplyHumidityChanged,
                                                   std::vector<AirconStateProposal>* outProposals) const {
    const double oldSupplyX = nodeProps.current_x;
    const double residual = loads.supplyX - oldSupplyX;
    auto& history = timestep_.boundaryIterations[airconKey];
    double relaxation = 0.5;
    const bool sameCandidate = history.regime == loads.regime &&
        std::abs(history.setpoint - nodeProps.current_pre_temp) < aircon::tol::kHistorySetpointK &&
        std::abs(history.flow - context.airFlowRate) < aircon::tol::kHistoryFlowM3s;
    const double df = residual - history.residual;
    // Safeguarded scalar secant acceleration of the boundary fixed
    // point. Restart on a changed control candidate or a growing defect.
    if (sameCandidate && std::abs(df) > aircon::tol::kHumidityDf &&
        std::abs(residual) <= 1.25 * std::abs(history.residual)) {
        const double alpha = -(oldSupplyX - history.x) / df;
        if (std::isfinite(alpha) && alpha > 0.0) relaxation = std::clamp(alpha, 0.1, 1.0);
    }
    if (aircon::humidity_control::enabled(nodeProps) && !aircon::humidity_control::simultaneous(nodeProps))
        relaxation = 1.0;
    history = {oldSupplyX, residual, nodeProps.current_pre_temp, context.airFlowRate, loads.regime};
    const bool boundaryChanged = aircon::latent::applySupplyHumidityToAirconNode(
        thermalNetwork, airconKey, loads, xTol, relaxation);
    if (logVerbosity_ > 0 && (boundaryChanged || logVerbosity_ >= 2)) {
        logLatentBoundary(logs, "capacity", airconKey, context.validData, loads,
                          nodeProps, context.airFlowRate, oldSupplyX, boundaryChanged);
    }
    if (!boundaryChanged) return false;
    if (supplyHumidityChanged) *supplyHumidityChanged = true;
    if (outProposals) {
        auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
        proposal.reasons = AirconRecomputeReason::SupplyHumidityChanged;
        outProposals->push_back(std::move(proposal));
    }
    // This load belongs to the old room moisture state. Do not
    // narrow a capacity bracket until its supply boundary settles.
    return true;
}

void AirconController::applyCoolingCoilCapacityCeiling(
    const VertexProperties& nodeProps,
    const RuntimeContext& context,
    const aircon::latent::LatentProcessResult& loads,
    std::optional<double>& maxHeatCapacity,
    std::string& sourceLabel) const {
    if (context.operationMode != OperationMode::Cooling) return;
    if (!aircon::humidity_control::enabled(nodeProps) && !aircon::latent::usesPhysicalCoil(nodeProps))
        return;
    // The coldest permitted wet coil also bounds cooling capacity.
    // Feed that bound into the shared capacity search so a large
    // sensible load cannot bypass the coil-temperature limit.
    auto floorData = context.validData;
    floorData.airconTemp = aircon::latent::minimumCoolingOutletTemperature(
        context.validData, nodeProps, context.airFlowRate, moistEnthalpyEnabled_);
    floorData.additionalSupplyXUpperBound = std::numeric_limits<double>::infinity();
    auto floorNode = nodeProps;
    floorNode.control_mode = AirconControlMode::HumidityPriority;
    floorNode.current_pre_rh = std::numeric_limits<double>::quiet_NaN();
    if (aircon::humidity_control::simultaneous(nodeProps))
        floorNode.ac_spec["latent_method"] = "none";
    const double floorSensible = archenv::DENSITY_DRY_AIR * context.airFlowRate *
        archenv::SPECIFIC_HEAT_AIR * std::max(0.0, floorData.indoorTemp - floorData.airconTemp);
    const double coilLimit = aircon::latent::totalHeatCapacity(
        aircon::latent::estimateLatentProcess(floorData, context.operationMode, floorSensible,
            context.airFlowRate, floorNode, moistEnthalpyEnabled_));
    if (coilLimit > aircon::tol::kCoilLimitW && (!maxHeatCapacity || coilLimit < *maxHeatCapacity)) {
        // The watt acceptance band must not permit a temperature
        // below the physical coil floor. Reserve that band inside
        // the coil-derived limit, without changing equipment Qmax.
        maxHeatCapacity = std::max(0.0,
            (coilLimit-aircon::capacity::kCapacityConvergenceAbsTol) /
            (1.0+aircon::capacity::kCapacityConvergenceRelTol));
        // At the exact physical floor, subtracting and re-adding
        // the watt tolerance can round one ulp below the load.
        // Do not start a room-temperature capacity search for it.
        const double exactFloorRoundoff = 64.0*std::numeric_limits<double>::epsilon()*
            std::max(1.0, coilLimit);
        if (loads.coilTemp >= nodeProps.min_coil_temperature - aircon::tol::kCoilHitK &&
            std::abs(aircon::latent::totalHeatCapacity(loads)-coilLimit) <= exactFloorRoundoff)
            maxHeatCapacity = coilLimit;
        sourceLabel = "min_coil_temperature";
    }
}

void AirconController::rebaseHumiditySearchesExcept(const std::vector<std::string>& fleetKeys,
                                                    const std::string& exceptKey) const {
    for (const auto& key : fleetKeys)
        if (key != exceptKey) timestep_.humiditySearchRebase.insert(key);
}

AirconController::CapacityUnitOutcome AirconController::advanceCapacityLimitSearch(
    VentilationNetwork& ventNetwork,
    const std::string& airconKey,
    VertexProperties& nodeProps,
    const RuntimeContext& context,
    const aircon::latent::LatentProcessResult& loads,
    bool coordinateHumidityCapacity,
    std::string& capacitySearchKey,
    std::optional<double>& pendingRecovery,
    std::ostream& logs,
    std::vector<AirconStateProposal>* outProposals) const {
    pendingRecovery.reset();
    AirconRecomputeReason unitReasons = AirconRecomputeReason::None;
    std::string sourceLabel = "unknown";
    auto maxHeatCapacity = aircon::capacity::resolveMaxHeatCapacity(
        nodeProps, context.operationMode, sourceLabel);
    const auto equipmentMaxHeatCapacity = maxHeatCapacity;
    applyCoolingCoilCapacityCeiling(nodeProps, context, loads, maxHeatCapacity, sourceLabel);
    const double sensibleQ = std::max(0.0, loads.sensibleHeatCapacity);
    const double latentQ = std::max(0.0, loads.latentHeatCapacity);
    double current = aircon::latent::totalHeatCapacity(loads);

    std::ostringstream oss;
    oss << "　" << airconKey << " 最大処理熱量=";
    if (maxHeatCapacity) {
        oss << std::fixed << std::setprecision(2) << *maxHeatCapacity << "W";
        oss << " (" << sourceLabel << " 基準)";
    } else {
        oss << "N/A";
    }
    oss << ", 現在処理熱量(全熱)=" << std::fixed << std::setprecision(2) << current
        << "W (顕熱=" << sensibleQ << "W, 潜熱=" << latentQ << "W)";

    // Re-bracket a settled humidistat near its current capacity root.
    // Other rooms may change the load; retain this unit's constrained
    // humidity boundary while recovering either excess or spare capacity.
    if (maxHeatCapacity && nodeProps.aircon_step.humidity_overcool_hold &&
        nodeProps.aircon_control_state == AirconControlState::CapacityLimited &&
        !timestep_.capacityLimitBracket.count(airconKey) && context.airFlowRate > aircon::tol::kHasFlowM3s) {
        const double old = nodeProps.current_pre_temp;
        const double width = capacitySearchWidthK(current - *maxHeatCapacity, context.airFlowRate);
        if (aircon::capacity::capacityExceedsLimit(current, *maxHeatCapacity)) {
            timestep_.capacityLimitBracket[airconKey] = {old, std::min(50.0, old + width), false};
        }
    }
    if (nodeProps.aircon_step.humidity_overcool_hold && timestep_.capacityLimitBracket.count(airconKey))
        timestep_.capacityLimitBracket.at(airconKey).interpolate = true;
    bool unitAdjusted = false;
    if (maxHeatCapacity && aircon::capacity::capacityExceedsLimit(current, *maxHeatCapacity)) {
        if (!aircon::humidity_control::enabled(nodeProps) &&
            aircon::airflow::isDuctCentralModel(nodeProps) && equipmentMaxHeatCapacity &&
            timestep_.capacityFlowBoost.insert(airconKey).second) {
            const auto flow = aircon::airflow::computeTargetFlowFromProcessedHeat(
                nodeProps, context.operationMode, *equipmentMaxHeatCapacity, nodeProps.vol_zero, 0.0);
            // A coil-temperature ceiling is NOT the equipment rating.
            // Using that small ceiling here could reduce airflow and
            // turn the requested-temperature retry into an extreme trial.
            if (flow && *flow > context.airFlowRate + aircon::airflow::kCapacityBoostFlowM3s) {
                bool changed = aircon::airflow::applyDuctCentralTargetFlow(
                    ventNetwork, nodeProps, context.operationMode, *flow,
                    aircon::airflow::kFanRatioTol, aircon::airflow::kCircuitFlowTolM3s);
                if (changed) {
                    timestep_.capacityLimitBracket.erase(airconKey);
                    nodeProps.current_pre_temp = nodeProps.current_requested_pre_temp;
                    if (outProposals) {
                        auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
                        proposal.reasons = AirconRecomputeReason::AirflowChanged;
                        outProposals->push_back(std::move(proposal));
                    }
                    writeDomainLog(logs, "空調", "能力判定: 最大側風量で要求設定を再評価 " + airconKey);
                    return CapacityUnitOutcome::FlowBoosted;
                }
            }
        }
        if (aircon::humidity_control::enabled(nodeProps) &&
            !timestep_.capacityLimitBracket.count(airconKey)) {
            const double old = nodeProps.current_pre_temp;
            const double width = capacitySearchWidthK(current - *maxHeatCapacity, context.airFlowRate);
            timestep_.capacityLimitBracket[airconKey] = {old, std::min(50.0, old+width), false};
            timestep_.capacityLimitBracket.at(airconKey).interpolate = true;
        }
        aircon::capacity::applyExceededCapacityAdjustment(
            airconKey,
            nodeProps,
            context.operationMode,
            context.validData.indoorTemp,
            context.airFlowRate,
            *maxHeatCapacity,
            current,
            timestep_.capacityLimitBracket,
            oss,
            unitAdjusted);
    } else if (maxHeatCapacity &&
               aircon::capacity::capacityWellBelowLimit(current, *maxHeatCapacity) &&
               timestep_.capacityLimitBracket.count(airconKey)) {
        aircon::capacity::applyUnderCapacityBracketAdjustment(
            airconKey,
            nodeProps,
            context.operationMode,
            context.validData.indoorTemp,
            context.airFlowRate,
            *maxHeatCapacity,
            current,
            timestep_.capacityLimitBracket,
            oss,
            unitAdjusted);
    } else {
        oss << " → OK";
        // A settled load inside the capacity band closes the search,
        // including when a different controller moved its root.
        if (maxHeatCapacity) timestep_.capacityLimitBracket.erase(airconKey);
        const bool atRequested = std::abs(nodeProps.current_pre_temp -
            nodeProps.current_requested_pre_temp) <= aircon::tol::kSetpointK;
        if ((nodeProps.aircon_control_state != AirconControlState::CapacityLimited || atRequested) &&
            !timestep_.capacityLimitBracket.count(airconKey)) {
            if (!nodeProps.aircon_step.humidity_overcool_hold)
                nodeProps.current_pre_temp = nodeProps.current_requested_pre_temp;
            nodeProps.aircon_control_state = AirconControlState::SetpointControlled;
        } else if (maxHeatCapacity && aircon::capacity::capacityWellBelowLimit(current, *maxHeatCapacity) &&
                   !timestep_.capacityLimitBracket.count(airconKey) &&
                   !aircon::humidity_control::enabled(nodeProps) &&
                   timestep_.capacityRecoveryAttempted.insert(airconKey).second) {
            // Trial, not unconditional release: re-solve at the request
            // and retain the hard capacity guard if that trial fails.
            nodeProps.current_pre_temp = nodeProps.current_requested_pre_temp;
            unitAdjusted = true;
            oss << ", 要求設定への復帰を試算";
        }
    }
    if (coordinateHumidityCapacity && timestep_.capacityLimitBracket.count(airconKey) && capacitySearchKey.empty())
        capacitySearchKey = airconKey;
    if (!unitAdjusted && maxHeatCapacity && nodeProps.aircon_step.humidity_overcool_hold &&
        nodeProps.aircon_control_state == AirconControlState::CapacityLimited &&
        !timestep_.capacityLimitBracket.count(airconKey) && context.airFlowRate > aircon::tol::kHasFlowM3s &&
        aircon::capacity::capacityWellBelowLimit(current, *maxHeatCapacity) &&
        nodeProps.current_pre_temp > nodeProps.current_requested_pre_temp-nodeProps.max_overcooling+aircon::tol::kTempSearchK) {
        pendingRecovery = *maxHeatCapacity;
    }
    if (unitAdjusted) unitReasons |= AirconRecomputeReason::CapacitySetpointChanged;
    writeDomainLog(logs, "空調", oss.str());

    if (outProposals) {
        auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
        proposal.processedHeatW = current;
        if (maxHeatCapacity) {
            proposal.maxCapacityW = *maxHeatCapacity;
            proposal.hasMaxCapacity = true;
        }
        proposal.currentFlowRate = context.airFlowRate;
        proposal.proposedFlowRate = context.airFlowRate;
        proposal.reasons = unitReasons;
        outProposals->push_back(std::move(proposal));
    }
    return unitAdjusted ? CapacityUnitOutcome::Adjusted : CapacityUnitOutcome::Unchanged;
}

AirconController::HumidityRecoveryOutcome AirconController::recoverHumiditySpareCapacity(
    const std::string& airconKey,
    VertexProperties& nodeProps,
    const RuntimeContext& context,
    const aircon::latent::LatentProcessResult& loads,
    double maxHeatCapacity,
    std::ostream& logs,
    std::vector<AirconStateProposal>* outProposals) const {
    const double desiredCoil = nodeProps.aircon_step.humidity_demand
        ? aircon::latent::humidityRequestedOutletTemperature(
            context.validData, nodeProps, context.airFlowRate, moistEnthalpyEnabled_)
        : context.validData.indoorTemp;
    if (nodeProps.current_pre_temp <= nodeProps.current_requested_pre_temp+aircon::tol::kTempBandK &&
        context.validData.airconTemp <= desiredCoil+aircon::tol::kTempBandK) {
        // Demand has fallen below capacity. Return to the humidistat
        // instead of forcing full output without a humidity need.
        nodeProps.aircon_control_state = AirconControlState::SetpointControlled;
        nodeProps.aircon_step.humidity_search_low = nodeProps.aircon_step.humidity_search_high =
            std::numeric_limits<double>::quiet_NaN();
        if (outProposals) {
            auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
            proposal.reasons = AirconRecomputeReason::CapacitySetpointChanged;
            outProposals->push_back(std::move(proposal));
        }
        return HumidityRecoveryOutcome::SettledToHumidistat;
    }
    const double floor = nodeProps.current_requested_pre_temp - nodeProps.max_overcooling;
    const double current = aircon::latent::totalHeatCapacity(loads);
    const double width = capacitySearchWidthK(maxHeatCapacity - current, context.airFlowRate);
    timestep_.capacityLimitBracket[airconKey] = {std::max(floor, nodeProps.current_pre_temp - width),
                                               nodeProps.current_pre_temp, false};
    timestep_.capacityLimitBracket.at(airconKey).interpolate = true;
    std::ostringstream oss;
    bool changed = false;
    aircon::capacity::applyUnderCapacityBracketAdjustment(
        airconKey, nodeProps, context.operationMode, context.validData.indoorTemp,
        context.airFlowRate, maxHeatCapacity, current, timestep_.capacityLimitBracket, oss, changed);
    writeDomainLog(logs, "空調", airconKey + oss.str());
    if (changed && outProposals) {
        auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
        proposal.reasons = AirconRecomputeReason::CapacitySetpointChanged;
        outProposals->push_back(std::move(proposal));
    }
    return changed ? HumidityRecoveryOutcome::BracketMoved : HumidityRecoveryOutcome::Unchanged;
}

bool AirconController::checkAndAdjustCapacity(ThermalNetwork& thermalNetwork,
                                              VentilationNetwork& ventNetwork,
                                              const SimulationConstants& constants,
                                              const FlowRateMap& flowRates,
                                              std::ostream& logs,
                                              int& /*totalIterations*/,
                                              bool* supplyHumidityChanged,
                                              double humidityAbsTol,
                                              std::vector<AirconStateProposal>* outProposals) const {
    moistEnthalpyEnabled_ = constants.moistEnthalpyEnabled;
    const double xTol = (humidityAbsTol > 0.0) ? humidityAbsTol : aircon::tol::kSupplyX;
    // 分岐: (1) 超過 → 公式で補正可能なら limitedSetpoint 適用、でなければ bracket 二分探索
    //       (2) 不足かつ bracket あり → 二分探索継続（設定温度を上げて再計算）
    //       (3) それ以外 → OK
    bool adjustmentMade = false;
    struct Candidate {
        std::string key;
        RuntimeContext context;
        aircon::latent::LatentProcessResult loads;
    };
    std::vector<Candidate> candidates;
    // Evaluate the whole fleet from one state, then apply boundaries together.
    // Updating one unit must not alter another unit's capacity observation.
    for (const auto& airconKey : getAirconKeys()) {
        auto& nodeProps = thermalNetwork.getNode(airconKey);
        if (!nodeProps.on) continue;
        if (aircon::humidity_control::idealRoomLoad(nodeProps)) continue;
        auto context = prepareRuntimeContext(airconKey, thermalNetwork, nodeProps, flowRates);
        auto loads = aircon::latent::estimateLatentProcess(
            context.validData, context.operationMode, context.heatCapacity, context.airFlowRate,
            nodeProps, moistEnthalpyEnabled_);
        candidates.push_back({airconKey, context, loads});
    }
    bool boundariesChanged = false;
    for (const auto& candidate : candidates) {
        if (applySupplyHumidityBoundary(thermalNetwork, candidate.key,
                                        thermalNetwork.getNode(candidate.key),
                                        candidate.context, candidate.loads, xTol, logs,
                                        supplyHumidityChanged, outProposals))
            boundariesChanged = true;
    }
    if (boundariesChanged) return false;
    // Keep other humidistats' thermal boundaries fixed while a capacity root
    // is being bracketed. Moving them simultaneously invalidates the bracket
    // observations and can repeatedly reopen the RH search.
    // Capacity roots also couple to one another through room temperatures.
    // Advance one root at a time, keeping all other temperature controls fixed.
    const bool coordinateHumidityCapacity = std::any_of(candidates.begin(), candidates.end(),
        [&](const Candidate& candidate) { return thermalNetwork.getNode(candidate.key).aircon_step.humidity_overcool_hold; });
    std::string capacitySearchKey;
    for (const auto& candidate : candidates) {
        if (coordinateHumidityCapacity && timestep_.capacityLimitBracket.count(candidate.key)) {
            capacitySearchKey = candidate.key;
            break;
        }
    }
    std::vector<std::string> fleetKeys;
    fleetKeys.reserve(candidates.size());
    for (const auto& candidate : candidates) fleetKeys.push_back(candidate.key);
    std::unordered_map<std::string, double> pendingHumidityCapacityRecovery;
    for (const auto& candidate : candidates) {
        const auto& airconKey = candidate.key;
        auto& nodeProps = thermalNetwork.getNode(airconKey);
        const auto& context = candidate.context;
        const bool searchHumidity = aircon::humidity_control::enabled(nodeProps) && nodeProps.aircon_step.humidity_overcool_hold &&
            nodeProps.aircon_control_state != AirconControlState::CapacityLimited &&
            context.airFlowRate > aircon::tol::kHasFlowM3s && std::isfinite(nodeProps.aircon_step.humidity_supply_request);
        if (!capacitySearchKey.empty() && (searchHumidity || airconKey != capacitySearchKey)) {
            // Revisit the deferred controller even if the other capacity
            // bracket closes without changing its setpoint in this pass.
            adjustmentMade = true;
            continue;
        }
        if (advanceHumidityOvercoolSearch(airconKey, nodeProps, context, logs, outProposals)) {
            adjustmentMade = true;
            continue;
        }
        std::optional<double> pendingRecovery;
        const auto outcome = advanceCapacityLimitSearch(
            ventNetwork, airconKey, nodeProps, context, candidate.loads,
            coordinateHumidityCapacity, capacitySearchKey, pendingRecovery, logs, outProposals);
        if (pendingRecovery) pendingHumidityCapacityRecovery[airconKey] = *pendingRecovery;
        if (outcome == CapacityUnitOutcome::FlowBoosted || outcome == CapacityUnitOutcome::Adjusted)
            adjustmentMade = true;
        if (outcome == CapacityUnitOutcome::Adjusted)
            rebaseHumiditySearchesExcept(fleetKeys, airconKey);
    }
    // Recover spare capacity only after the free humidistats settle. Chasing
    // their intermediate loads would restart the capacity root at every step.
    if (!adjustmentMade) {
        for (const auto& candidate : candidates) {
            const auto found = pendingHumidityCapacityRecovery.find(candidate.key);
            if (found == pendingHumidityCapacityRecovery.end()) continue;
            const auto recovery = recoverHumiditySpareCapacity(
                candidate.key, thermalNetwork.getNode(candidate.key), candidate.context,
                candidate.loads, found->second, logs, outProposals);
            if (recovery == HumidityRecoveryOutcome::SettledToHumidistat)
                adjustmentMade = true;
            else if (recovery == HumidityRecoveryOutcome::BracketMoved) {
                rebaseHumiditySearchesExcept(fleetKeys, candidate.key);
                adjustmentMade = true;
            }
            break;
        }
    }
    return adjustmentMade;
}

bool AirconController::checkAndAdjustDuctCentralAirflow(ThermalNetwork& thermalNetwork,
                                                        VentilationNetwork& ventNetwork,
                                                        const FlowRateMap& flowRates,
                                                        std::ostream& logs,
                                                        bool* supplyHumidityChanged,
                                                        double humidityAbsTol,
                                                        std::vector<AirconStateProposal>* outProposals,
                                                        aircon::airflow::HeatingFanSpeedSearch* search) const {
    bool adjustmentMade = false;
    (void)supplyHumidityChanged;
    (void)humidityAbsTol;

    for (const auto& airconKey : getAirconKeys()) {
        auto& nodeProps = thermalNetwork.getNode(airconKey);
        if (!aircon::airflow::isDuctCentralModel(nodeProps)) {
            continue;
        }

        if (!nodeProps.on) {
            const auto mode = aircon::network_utils::fanMode(nodeProps);
            bool changed = aircon::airflow::applyDuctCentralTargetFlow(
                ventNetwork, nodeProps, mode, nodeProps.vol_zero,
                aircon::airflow::kFanRatioTol, aircon::airflow::kCircuitFlowTolM3s);
            if (changed) {
                adjustmentMade = true;
                if (outProposals) {
                    auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
                    proposal.reasons = AirconRecomputeReason::AirflowChanged;
                    outProposals->push_back(std::move(proposal));
                }
            }
            continue;
        }

        if (aircon::humidity_control::enabled(nodeProps) ||
            aircon::humidity_control::idealRoomLoad(nodeProps)) {
            // Humidistat: hold airflow during room/coil search.
            // Ideal room load: no equipment airflow tracking (loads only).
            continue;
        }

        auto context = prepareRuntimeContext(airconKey, thermalNetwork, nodeProps, flowRates);
        const auto loads = aircon::latent::estimateLatentProcess(
            context.validData, context.operationMode, context.heatCapacity, context.airFlowRate,
            nodeProps, moistEnthalpyEnabled_);
        AirconRecomputeReason unitReasons = AirconRecomputeReason::None;
        const double measuredHeatW = aircon::latent::totalHeatCapacity(loads);

        double controlledRoomTemp = context.validData.setTemp;
        if (!nodeProps.set_node.empty()) {
            (void)aircon::network_utils::tryGetTempFromThermalNetwork(
                thermalNetwork, nodeProps.set_node, controlledRoomTemp);
        }
        const auto heatBasis = aircon::airflow::selectFlowHeatBasis(
            nodeProps, context.operationMode, measuredHeatW, controlledRoomTemp,
            nodeProps.aircon_step.aircon_flow_unmet_boost);
        nodeProps.aircon_step.aircon_flow_unmet_boost = heatBasis.unmetBoost;
        double heatForFlowW = heatBasis.heatW;
        if (timestep_.capacityFlowBoost.count(airconKey)) {
            std::string source;
            if (auto maximum = aircon::capacity::resolveMaxHeatCapacity(nodeProps, context.operationMode, source))
                heatForFlowW = *maximum;
        }
        const bool useExogenousHeatForFlow = heatBasis.exogenous;

        bool heldAtMinimumFlow = false;
        double minProcessHeatW = 0.0;
        if (const auto* spec = nodeProps.getAirconSpec()) {
            const char* modeKeyStr =
                (context.operationMode == OperationMode::Cooling) ? "cooling" : "heating";
            if (const auto qMinKW = spec->getMinProcess(modeKeyStr)) {
                if (*qMinKW > 0.0) minProcessHeatW = *qMinKW * 1000.0;
            }
        }
        auto targetFlowOpt = aircon::airflow::computeTargetFlowFromProcessedHeat(
            nodeProps, context.operationMode, heatForFlowW, nodeProps.vol_zero, minProcessHeatW,
            &heldAtMinimumFlow);
        if (!targetFlowOpt) {
            continue;
        }
        // ON/OFFのホールド状態はcontrolAllAirconsだけが更新する。
        // 極小目標は 0 にスナップし、0.00→0.00 の再計算ループを防ぐ。
        // flowRates 側に数値残差が残っても、実質ゼロ同士なら更新しない。
        double targetFlow = *targetFlowOpt;
        if (targetFlow < aircon::airflow::kAbsFlowSnapM3s) {
            targetFlow = 0.0;
        }
        const double currentFlow = std::isfinite(context.airFlowRate) ? std::abs(context.airFlowRate) : 0.0;
        const double flowTol = std::max({aircon::airflow::kMinCircuitFlowTolM3s, aircon::airflow::kAbsFlowMatchM3s * 0.1,
                                         std::max({targetFlow, currentFlow, aircon::airflow::kAbsFlowSnapM3s}) *
                                         aircon::airflow::kFanRatioTol});

        // ファン枝があれば速度比だけを載せ、固定風量は触らない。無いときだけ vol を書く。
        // 達成風量が目標と kAbsFlowMatchM3s 以内なら速度比も触らない（0.05→0.05 の再計算防止）。
        bool fanPresent = false;
        bool edgeUpdated = false;
        auto* heatingSearch = nodeProps.current_mode == AirconRequestedMode::Heating &&
            nodeProps.aircon_control_state != AirconControlState::CapacityLimited ? search : nullptr;
        const bool searchWasActive = heatingSearch && heatingSearch->ownsSpeed();
        if (std::abs(currentFlow - targetFlow) > aircon::airflow::kAbsFlowMatchM3s || searchWasActive) {
            aircon::airflow::DuctCentralFlowWrite write;
            write.ratioTol = aircon::airflow::kFanRatioTol;
            write.fixedFlowTolM3s = flowTol;
            write.fanUpdate = aircon::airflow::FanSpeedUpdate::Damped;
            write.search = heatingSearch;
            write.fanPresent = &fanPresent;
            write.requireIntakeForFixedFlow = true;
            edgeUpdated = aircon::airflow::applyDuctCentralTargetFlow(
                ventNetwork, nodeProps, context.operationMode, targetFlow, write);
            if (heatingSearch && !searchWasActive && heatingSearch->ownsSpeed()) {
                writeDomainLog(logs, "空調", airconKey + " 暖房ファン速度探索に切替");
            }
        }

        if (!edgeUpdated) {
            if (outProposals && unitReasons != AirconRecomputeReason::None) {
                auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
                proposal.processedHeatW = measuredHeatW;
                if (useExogenousHeatForFlow) {
                    proposal.maxCapacityW = heatForFlowW;
                    proposal.hasMaxCapacity = true;
                }
                proposal.currentFlowRate = context.airFlowRate;
                proposal.proposedFlowRate = targetFlow;
                proposal.reasons = unitReasons;
                outProposals->push_back(std::move(proposal));
            }
            continue;
        }

        adjustmentMade = true;
        unitReasons |= AirconRecomputeReason::AirflowChanged;
        std::ostringstream oss;
        oss << "　" << airconKey
            << " DUCT_CENTRAL風量補正: 基準熱量(" << heatBasis.label << ")="
            << std::fixed << std::setprecision(2) << heatForFlowW << "W"
            << " (計測=" << measuredHeatW << "W)"
            << (fanPresent ? ", ファン速度比を更新" : "")
            << ", 風量 " << context.airFlowRate << "→" << targetFlow << " m3/s"
            << (heldAtMinimumFlow ? ", 最低風量維持" : "")
            << ", 再計算要求";
        writeDomainLog(logs, "空調", oss.str());

        if (outProposals) {
            auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
            proposal.processedHeatW = measuredHeatW;
            if (useExogenousHeatForFlow) {
                proposal.maxCapacityW = heatForFlowW;
                proposal.hasMaxCapacity = true;
            }
            proposal.currentFlowRate = context.airFlowRate;
            proposal.proposedFlowRate = targetFlow;
            proposal.reasons = unitReasons;
            outProposals->push_back(std::move(proposal));
        }
    }
    return adjustmentMade;
}

const std::vector<std::string>& AirconController::getAirconKeys() const {
    if (!airconKeysCacheInitialized_) {
        airconKeysOrdered_.clear();
        airconKeysOrdered_.reserve(airconModels.size());
        for (const auto& kv : airconModels) {
            airconKeysOrdered_.push_back(kv.first);
        }
        std::sort(airconKeysOrdered_.begin(), airconKeysOrdered_.end());
        airconKeysCacheInitialized_ = true;
    }
    return airconKeysOrdered_;
}

std::vector<double> AirconController::collectAirconDataValues(ThermalNetwork& thermalNetwork,
                                                              const FlowRateMap& flowRates,
                                                              const std::string& dataType) const {
    const auto& keys = getAirconKeys();
    std::vector<double> values(keys.size(), 0.0);
    for (size_t i = 0; i < keys.size(); ++i) {
        const std::string& airconKey = keys[i];
        const auto& nodeProps = thermalNetwork.getNode(airconKey);
        try {
            if (dataType == "airconTemp") {
                double t = 0.0;
                if (aircon::network_utils::tryGetTempFromThermalNetwork(thermalNetwork, nodeProps.key, t)) values[i] = t;
            } else if (dataType == "inTemp") {
                if (!nodeProps.in_node.empty()) {
                    double t = 0.0;
                    if (aircon::network_utils::tryGetTempFromThermalNetwork(thermalNetwork, nodeProps.in_node, t)) values[i] = t;
                }
            } else if (dataType == "flow") {
                values[i] = aircon::network_utils::getAirconProcessFlowRate(
                    flowRates, nodeProps.in_node, nodeProps.key);
            } else if (dataType == "roomRelativeHumidity" || dataType == "humidityUnmet" || dataType == "temperatureUnmet") {
                const auto& room = thermalNetwork.getNode(nodeProps.set_node);
                const double rh = 100.0 * archenv::STANDARD_ATMOSPHERIC_PRESSURE * room.current_x /
                    (0.622 + room.current_x) / archenv::saturation_vapor_pressure(room.current_t);
                if (dataType == "roomRelativeHumidity") values[i] = rh;
                else if (dataType == "humidityUnmet") values[i] =
                    nodeProps.current_mode == AirconRequestedMode::Cooling &&
                            std::isfinite(nodeProps.current_pre_rh)
                        ? std::max(0.0, rh - nodeProps.current_pre_rh)
                        : 0.0;
                else
                    values[i] = nodeProps.current_mode == AirconRequestedMode::Cooling
                                      ? std::max(0.0, room.current_t - nodeProps.current_requested_pre_temp)
                                      : nodeProps.current_mode == AirconRequestedMode::Heating
                                            ? std::max(0.0, nodeProps.current_requested_pre_temp - room.current_t)
                                            : nodeProps.current_mode == AirconRequestedMode::Auto
                                                  ? std::abs(room.current_t - nodeProps.current_requested_pre_temp)
                                                  : 0.0;
            } else if (dataType == "sensibleHeatCapacity" || dataType == "latentHeatCapacity" || dataType == "reheatCapacity") {
                // 処理熱量は「実機出力」として扱うため、OFF時は 0 を返す。
                // 出力収集は副作用なし（supplyX のグラフ適用は外側ループ側の正本）。
                if (!nodeProps.on) {
                    values[i] = 0.0;
                    continue;
                }
                if (aircon::humidity_control::idealRoomLoad(nodeProps)) {
                    if (dataType == "reheatCapacity") {
                        values[i] = 0.0;
                    } else if (dataType == "sensibleHeatCapacity") {
                        // モード方向の需要だけを正で報告（逆符号は 0）。
                        const double q = nodeProps.required_heat_w;
                        if (!std::isfinite(q)) {
                            values[i] = 0.0;
                        } else if (nodeProps.current_mode == AirconRequestedMode::Cooling) {
                            values[i] = std::max(0.0, -q);
                        } else if (nodeProps.current_mode == AirconRequestedMode::Heating) {
                            values[i] = std::max(0.0, q);
                        } else {
                            values[i] = std::abs(q);
                        }
                    } else {
                        values[i] = std::isfinite(nodeProps.aircon_step.required_latent_w)
                            ? std::max(0.0, nodeProps.aircon_step.required_latent_w) : 0.0;
                    }
                    continue;
                }
                auto context = prepareRuntimeContext(airconKey, thermalNetwork, nodeProps, flowRates);
                const auto loads = aircon::latent::estimateLatentProcess(
                    context.validData, context.operationMode, context.heatCapacity, context.airFlowRate,
                    nodeProps, moistEnthalpyEnabled_);
                values[i] = dataType == "reheatCapacity" ? loads.reheatCapacity : (dataType == "sensibleHeatCapacity")
                                ? loads.sensibleHeatCapacity
                                : loads.latentHeatCapacity;
            }
        } catch (...) {
            values[i] = 0.0;
        }
    }
    return values;
}

AirconController::LatentFeedbackStats
AirconController::applyLatentFeedbackToThermal(ThermalNetwork& thermalNetwork,
                                               const FlowRateMap& flowRates,
                                               double relaxation,
                                               std::ostream& logs) const {
    LatentFeedbackStats stats{};
    if (!(relaxation > 0.0)) return stats;
    // moist enthalpy 経路と二重になるため無効
    if (moistEnthalpyEnabled_) return stats;
    const double alpha = std::min(1.0, relaxation);

    for (const auto& airconKey : getAirconKeys()) {
        auto& nodeProps = thermalNetwork.getNode(airconKey);
        if (!nodeProps.on) continue;
        if (aircon::humidity_control::idealRoomLoad(nodeProps)) continue;
        try {
            auto context = prepareRuntimeContext(airconKey, thermalNetwork, nodeProps, flowRates);
            if (context.operationMode != OperationMode::Cooling) continue;
            const auto loads = aircon::latent::estimateLatentProcess(
                context.validData, context.operationMode, context.heatCapacity, context.airFlowRate,
                nodeProps, moistEnthalpyEnabled_);
            aircon::latent::applySupplyHumidityToAirconNode(thermalNetwork, airconKey, loads);
            const double latentQ = std::max(0.0, loads.latentHeatCapacity);
            if (!(latentQ > 0.0)) continue;
            if (nodeProps.in_node.empty()) continue;

            // set_node が固定温度行で拘束されるケースでは、
            // in_node への heat_source 注入が熱収支残差として残りやすい。
            // （制御ノードの熱負荷は別経路で評価されるため、ここでは注入を抑止）
            bool targetIsActiveSetpointNode = false;
            for (const auto& key : getAirconKeys()) {
                const auto& ac = thermalNetwork.getNode(key);
                if (!ac.on) continue;
                if (!ac.set_node.empty() && ac.set_node == nodeProps.in_node) {
                    targetIsActiveSetpointNode = true;
                    break;
                }
            }
            if (targetIsActiveSetpointNode) {
                if (logVerbosity_ >= 1) {
                    std::ostringstream oss;
                    oss << "　潜熱フィードバック: " << airconKey
                        << " は setpoint 固定ノード(" << nodeProps.in_node
                        << ")への注入をスキップ";
                    writeDomainLog(logs, "空調", oss.str());
                }
                continue;
            }

            auto& inNode = thermalNetwork.getNode(nodeProps.in_node);
            const double deltaQ = -alpha * latentQ; // 冷房除湿は室側の熱源としては負（除熱）
            inNode.heat_source += deltaQ;
            stats.maxAppliedHeatW = std::max(stats.maxAppliedHeatW, std::abs(deltaQ));

            if (logVerbosity_ >= 2) {
                std::ostringstream oss;
                oss << "　潜熱フィードバック: " << airconKey
                    << " in_node=" << nodeProps.in_node
                    << " latent=" << latentQ << "W"
                    << " alpha=" << alpha
                    << " applied=" << deltaQ << "W";
                writeDomainLog(logs, "空調", oss.str());
            }
        } catch (const std::exception& e) {
            writeDomainLog(logs, "空調", std::string("[ERROR] 潜熱フィードバック ") + airconKey + " - " + e.what());
        }
    }
    return stats;
}

void AirconController::clearCouplingWarmStart() {
    warm_.humidityAirflowWarmRatio.clear();
    warm_.prevAirconStateSig = 0;
    warm_.havePrevAirconStateSig = false;
}

void AirconController::observeAirconStateSignature(std::uint64_t sig) {
    warm_.prevAirconStateSig = sig;
    warm_.havePrevAirconStateSig = true;
}

bool AirconController::shouldForceMinTwoCouplingIters(std::uint64_t currentSig) const {
    if (!warm_.havePrevAirconStateSig) {
        return true;
    }
    return currentSig != warm_.prevAirconStateSig;
}

void AirconController::applyPreset(ThermalNetwork& thermalNetwork,
                                   std::ostream& logs) const {
    auto& graph = thermalNetwork.getGraph();
    // 順序を決定的にしてログ/挙動の再現性を上げる
    for (const auto& airconKey : getAirconKeys()) {
        auto& nodeProps = thermalNetwork.getNode(airconKey);
        const AirconRequestedMode mode = nodeProps.current_mode;
        if (mode == AirconRequestedMode::Off) {
            nodeProps.on = false;
        } else {
            const auto it = warm_.lastAppliedMode.find(airconKey);
            const bool firstOrWasOff =
                (it == warm_.lastAppliedMode.end() || it->second == AirconRequestedMode::Off);
            const bool modeSwitched = (it != warm_.lastAppliedMode.end() &&
                                       it->second != AirconRequestedMode::Off && it->second != mode);
            // 初回・OFF→運転・暖房↔冷房切替は ON で開始。モード継続時は前ステップの ON/OFF を維持。
            if (firstOrWasOff || modeSwitched) {
                nodeProps.on = true;
            }
        }
        warm_.lastAppliedMode[airconKey] = mode;
        std::string target = nodeProps.set_node.empty() ? nodeProps.key : nodeProps.set_node;
        writeDomainLog(logs, "空調",
                 std::string("　エアコン設定（初期化）: ") + target +
                     " ON/OFF=" + (nodeProps.on ? "ON" : "OFF"));
        if (!nodeProps.set_node.empty()) {
            const auto& mapping = thermalNetwork.getKeyToVertex();
            auto it = mapping.find(nodeProps.set_node);
            if (it != mapping.end()) {
                graph[it->second].calc_t = true;
            }
        }
    }
}
