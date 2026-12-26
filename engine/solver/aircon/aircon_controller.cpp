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

namespace {
constexpr double kAirDensity = archenv::DENSITY_DRY_AIR;         // [kg/m^3]
constexpr double kAirSpecificHeat = archenv::SPECIFIC_HEAT_AIR;   // [J/(kg·K)]

inline double clampHeatCapacity(double value) {
    if (!std::isfinite(value)) {
        return 0.0;
    }
    return value;
}

// 設定室から直接吸い込む個別空調（温度優先）で、室温が設定の不要側にあるか。
// 最短停止時間があると OFF から起動できないので対象にしない。
bool startsSatisfied(const ThermalNetwork& network, const VertexProperties& unit) {
    if ((unit.model != "RAC" && unit.model != "CRIEPI") || unit.set_node.empty() ||
        unit.in_node != unit.set_node ||
        unit.control_mode != AirconControlMode::TemperaturePriority ||
        unit.min_on_timesteps.value_or(0) > 0 || unit.min_off_timesteps.value_or(0) > 0) {
        return false;
    }
    double room = 0.0;
    if (!aircon::network_utils::tryGetTempFromThermalNetwork(network, unit.set_node, room)) {
        return false;
    }
    return (unit.current_mode == AirconRequestedMode::Heating &&
            room > unit.current_requested_pre_temp) ||
           (unit.current_mode == AirconRequestedMode::Cooling &&
            room < unit.current_requested_pre_temp);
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
    bindings_.clear();
    warm_.lastAppliedMode.clear();
    warm_.startedOff.clear();
    clearCouplingWarmStart();
    resetTimestepControlSearches();

    // acmodel側のログ設定
    acmodel::setLogger([&logs](const std::string& message) {
        // acmodel::log 側で [acmodel] プレフィックスを付けるため、ここでは付けない
        writeDomainLog(logs, "空調", message);
    });
    acmodel::setLogVerbosity(logVerbosity_);

    const auto& graph = thermalNetwork.getGraph();
    const auto& vertices = graph.vertices();
    int initialized = 0;

    for (auto vertex : vertices) {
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
        for (auto vertex : vertices) {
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

    double flowRate = aircon::network_utils::getAirconProcessFlowRate(flowRates, inNode, airconNode) *
        aircon::network_utils::getAirconProcessMassFlowRatio(thermalNetwork, inNode, airconNode);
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
        aircon::network_utils::getAirconProcessFlowRate(flowRates, inNode, airconNode) *
        aircon::network_utils::getAirconProcessMassFlowRatio(thermalNetwork, inNode, airconNode);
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
    context.fanFlowRate = aircon::network_utils::getAirconProcessFlowRate(
        flowRates, nodeProps.in_node, nodeProps.key);
    context.airFlowRate = context.fanFlowRate * aircon::network_utils::getAirconProcessMassFlowRatio(
        thermalNetwork, nodeProps.in_node, nodeProps.key);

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
    const auto& keys = getAirconKeys();
    for (std::size_t unitIndex = 0; unitIndex < keys.size(); ++unitIndex) {
        auto& node = thermalNetwork.getGraph()[unitVertex(thermalNetwork, unitIndex)];
        if (airconHumidityPassthrough(node)) {
            node.aircon_moisture_removal_kg_s = 0.0;
        }
    }
}

// Only inlet/unit pairs are read by control, acceptance and equipment
// output. Preserve the direction and summation order of parallel branches.
FlowRateMap AirconController::collectProcessFlows(const ThermalNetwork& thermal,
                                                 const VentilationNetwork& ventilation) const {
    const auto& graph = ventilation.getGraph();
    const auto& vertices = ventilation.getKeyToVertex();
    // A graph can be populated directly, without the network index.
    if (vertices.size() != graph.vertexCount()) return ventilation.collectFlowRateMap();
    FlowRateMap flows;
    const auto collect = [&](Vertex from, Vertex to) {
        double total = 0.;
        bool found = false;
        for (auto e : graph.outEdges(from)) {
            if (graph.target(e) != to) continue;
            found = true;
            total += graph[e].flow_rate;
        }
        if (found) flows.emplace(std::make_pair(graph[from].key, graph[to].key), total);
    };
    for (std::size_t i = 0; i < getAirconKeys().size(); ++i) {
        const auto& unit = thermal.getGraph()[unitVertex(thermal, i)];
        const auto inlet = vertices.find(unit.in_node), ac = vertices.find(unit.key);
        if (inlet == vertices.end() || ac == vertices.end()) continue;
        collect(inlet->second, ac->second);
        collect(ac->second, inlet->second);
    }
    return flows;
}

void AirconController::prepareAirflowForSolve(ThermalNetwork& thermalNetwork,
                                              VentilationNetwork& ventNetwork) const {
    std::optional<FlowRateMap> flows;  // DUCT_CENTRAL があるときだけ、風量を変える前の値を 1 回集める
    const auto& keys = getAirconKeys();
    for (std::size_t unitIndex = 0; unitIndex < keys.size(); ++unitIndex) {
        const auto& key = keys[unitIndex];
        auto& node = thermalNetwork.getGraph()[unitVertex(thermalNetwork, unitIndex)];
        if (!aircon::airflow::isDuctCentralModel(node)) continue;
        if (!flows) flows = collectProcessFlows(thermalNetwork, ventNetwork);
        const bool humidistat = aircon::humidity_control::enabled(node);
        if (!humidistat) warm_.humidityAirflowWarmRatio.erase(key);
        const double current = aircon::network_utils::getAirconProcessFlowRate(*flows, node.in_node, key);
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
        double target = std::max(node.vol_zero, node.aircon_step.duct_fan_only_m3s);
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
            aircon::airflow::kFanTrialRatioTol, aircon::airflow::kCircuitFlowTolM3s);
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
                                         std::optional<double> heatingRestartBandK,
                                         const aircon::onoff::OnOffTimingLimits& onOffTiming,
                                         bool provisionalSwitch,
                                         bool allowFanOnly) const {
    bool allControlled = true;
    const double configuredFloorK = std::max(0.0, restartBandFloorK);
    const bool throttleOnOff = aircon::onoff::shouldThrottleOnOffControl(onOffTiming);

    const auto& keys = getAirconKeys();
    const bool batch = keys.size() > 1 && aircon::humidity_control::coupledEnabled();
    struct Decision {
        Vertex vertex;
        const std::string& key;
        AirconControlResult result;
        aircon::onoff::OnOffPolicy policy;
        aircon::onoff::MinProcessPlan minimumPlan;
        bool useRequiredHeat, humidistat, overcool, minimum;
    };
    std::vector<Decision> pending;
    if (batch) pending.reserve(keys.size());
    auto apply = [&](const Decision& d) {
        auto& unit = thermalNetwork.getGraph()[d.vertex];
        const bool wasOn = unit.on;
        if (d.result.on) warm_.startedOff.erase(d.key);
        if (d.humidistat) {
            unit.aircon_step.humidity_overcool_hold = d.overcool;
            unit.aircon_step.aircon_min_process_hold = d.minimum;
        } else {
            finalizeOrdinaryMinProcess(unit, d.policy, d.minimumPlan, d.useRequiredHeat, d.result.on, false);
        }
        writeDomainLog(logFile, "空調", d.result.logMessage);
        applyOnOffControlResult(thermalNetwork, d.key, unit, d.result, humidityAbsTol,
                                allControlled, supplyHumidityChanged, outProposals);
        // A provisional stop and its minimum-speed retry are candidates
        // within one timestep. Existing timing guards still apply to both.
        if (!d.humidistat && !provisionalSwitch)
            aircon::onoff::commitOnOffHold(wasOn, unit.on, timestep_.onOffHold[d.key]);
    };

    for (std::size_t unitIndex = 0; unitIndex < keys.size(); ++unitIndex) {
        const auto& airconKey = keys[unitIndex];
        const Vertex vertex = unitVertex(thermalNetwork, unitIndex);
        auto& nodeProps = thermalNetwork.getGraph()[vertex];
        // OFF から解き始めた時刻は、ON から解いた場合の負荷判定に合わせて再起動幅を使わない。
        // 幅は停止後の再起動用で、起動要求のあった時刻を停止のまま残すためのものではない。
        const bool startedOff = !nodeProps.on && warm_.startedOff.count(airconKey) > 0;
        const double floorK = startedOff ? 0.0 : aircon::onoff::usesOrdinaryHeatingRestartBand(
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

        AirconControlResult result{false, nodeProps.on, ""};
        const bool humidityEnabled = aircon::humidity_control::enabled(nodeProps);
        bool overcool = nodeProps.aircon_step.humidity_overcool_hold;
        bool minimum = nodeProps.aircon_step.aircon_min_process_hold;
        if (throttleOnOff) {
            result.logMessage = nodeProps.key + " エアコン: 制御間引き (状態維持)";
        } else {
            result = controlAircon(nodeProps, currentTemp, targetTemp, tolerance, logFile,
                                   useRequiredHeat, nodeProps.required_heat_w,
                                   aircon::onoff::kLoadDeadbandW, policy.restartBandFloorK);
            if (humidityEnabled) {
                applyHumidistatOnOffOverride(thermalNetwork, airconKey, nodeProps, result,
                                             currentTemp, targetTemp, configuredFloorK, flowRates, overcool, minimum);
            }
            const std::uint32_t minOn = aircon::onoff::resolveMinOnTimesteps(
                nodeProps.min_on_timesteps, onOffTiming.minOnTimesteps);
            const std::uint32_t minOff = aircon::onoff::resolveMinOffTimesteps(
                nodeProps.min_off_timesteps, onOffTiming.minOffTimesteps);
            // Explicit OFF always wins. An intermediate ON/OFF guess is not
            // an accepted transition and must not change the duration guard.
            if ((minOn || minOff) && nodeProps.current_mode != AirconRequestedMode::Off) {
                const auto previous = warm_.onOffDurationBeganOn.find(airconKey);
                const bool acceptedOn = previous != warm_.onOffDurationBeganOn.end()
                    ? previous->second : nodeProps.on;
                const auto guard = aircon::onoff::applyMinOnOffDuration(
                    result.on, acceptedOn, warm_.onOffDuration[airconKey], minOn, minOff);
                if (guard.held) {
                    result.on = guard.shouldBeOn;
                    result.stateChanged = result.on != nodeProps.on;
                    result.logMessage += " (min_onoff_duration)";
                }
            }
        }

        const bool wasOn = nodeProps.on;
        // 湿度優先は過冷却床ロックアウトとファンのみ運転を持つ。温度の
        // onoff_hold で上書きすると、停止判定やドライ還気混合が崩れる。
        if (!humidityEnabled && nodeProps.current_mode != AirconRequestedMode::Off) {
            const bool restart = result.on && !wasOn;
            const auto held = aircon::onoff::holdOscillatingOnOff(
                result.on, wasOn, timestep_.onOffHold[airconKey]);
            result.on = held.shouldBeOn;
            result.stateChanged = result.on != wasOn;
            if (held.held) {
                result.logMessage += " (onoff_hold)";
                // #404. Keep the compressor locked OFF. Compare a solved
                // circulation-only point with OFF once, including overcooling.
                auto& step = nodeProps.aircon_step;
                const double error = currentTemp - targetTemp;
                if (allowFanOnly && !held.shouldBeOn) {
                    if (step.duct_fan_only_m3s > 0.) {
                        if (!(std::abs(error) < step.duct_off_error_k)) {
                            step.duct_fan_only_m3s = 0.;
                            result.logMessage += " (duct-fan-only reverted)";
                        }
                    } else if (restart && error > 0. && step.duct_off_error_k == 0. &&
                               minProcessKW.value_or(0.) > 0.) {
                        const auto flow = aircon::airflow::computeTargetFlowFromProcessedHeat(
                            nodeProps, OperationMode::Cooling, 1000. * *minProcessKW);
                        step.duct_off_error_k = error;
                        step.duct_fan_only_m3s = flow.value_or(0.);
                        result.logMessage += " (duct-fan-only trial)";
                    }
                }
            }
        }
        Decision decision{vertex, airconKey, std::move(result), policy, minPlan, useRequiredHeat,
                          humidityEnabled, overcool, minimum};
        if (batch) pending.push_back(std::move(decision));
        else apply(decision);
    }

    // All proposals see the same solved network. A topology change invalidates
    // old response slopes, but not minimum-duration or oscillation guards.
    for (const auto& d : pending) apply(d);
    if (batch && !allControlled) {
        timestep_.capacityLimitBracket.clear();
        timestep_.boundaryIterations.clear();
        timestep_.fanSpeedFixedPoint.clear();
        for (const auto& d : pending) {
            auto& unit = thermalNetwork.getGraph()[d.vertex];
            if (d.humidistat && d.result.stateChanged) timestep_.humidityFanTrialDone.erase(d.key);
            if (unit.aircon_step.humidity_overcool_hold) {
                unit.aircon_step.humidity_search_low = unit.aircon_step.humidity_search_high =
                    std::numeric_limits<double>::quiet_NaN();
                timestep_.humiditySearchRebase.erase(d.key);
            }
        }
    }
    return allControlled;
}

const std::vector<std::string>& AirconController::getAirconKeys() const {
    if (!airconKeysCacheInitialized_) {
        airconKeysOrdered_.clear();
        bindings_.clear();
        airconKeysOrdered_.reserve(airconModels.size());
        for (const auto& kv : airconModels) {
            airconKeysOrdered_.push_back(kv.first);
        }
        std::sort(airconKeysOrdered_.begin(), airconKeysOrdered_.end());
        airconKeysCacheInitialized_ = true;
    }
    return airconKeysOrdered_;
}

Vertex AirconController::unitVertex(const ThermalNetwork& network, std::size_t index) const {
    if (boundNetwork_ != &network || boundRevision_ != network.getTopologyRevision() ||
        bindings_.size() != airconKeysOrdered_.size()) {
        bindings_.assign(airconKeysOrdered_.size(), UnitBinding{});
        boundNetwork_ = &network;
        boundRevision_ = network.getTopologyRevision();
    }
    auto& slot = bindings_[index].unit;
    const auto& key = airconKeysOrdered_[index];
    // A different graph may occupy the same address with the same revision.
    if (!slot || *slot >= network.getGraph().vertexCount() || network.getGraph()[*slot].key != key)
        slot = network.getKeyToVertex().at(key);
    return *slot;
}

// Called inside forEachOutputUnit after unitVertex has checked the graph.
const VertexProperties& AirconController::controlRoom(const ThermalNetwork& network, std::size_t index,
                                                       const std::string& key) const {
    auto& slot = bindings_[index].room;
    const auto& graph = network.getGraph();
    if (!slot || *slot >= graph.vertexCount() || graph[*slot].key != key)
        slot = network.getKeyToVertex().at(key);
    return graph[*slot];
}

// 室参照と機器負荷の失敗は独立。機器自体の欠落は従来どおり呼出元に通知する。
template<class Read>
void AirconController::forEachOutputUnit(const std::vector<std::string>& keys, ThermalNetwork& network, Read read,
                       OutputTrace trace, const char* fields) const {
    for (size_t i = 0; i < keys.size(); ++i) {
        const auto& unit = network.getGraph()[unitVertex(network, i)];
        try {
            read(i, unit);
        } catch (...) {
            // v2.3.0 互換。取得できなかった機器の列は初期値のまま。
            if (trace.logs) {
                *trace.logs << "[WARN] aircon_output_fallback step_index=" << trace.stepIndex
                            << " unit=" << keys[i] << " fields=" << fields << '\n';
            }
        }
    }
}

namespace {

double idealSensibleOutput(const VertexProperties& unit) {
    const double q = unit.required_heat_w;
    if (!std::isfinite(q)) return 0.0;
    if (unit.current_mode == AirconRequestedMode::Cooling) return std::max(0.0, -q);
    if (unit.current_mode == AirconRequestedMode::Heating) return std::max(0.0, q);
    return std::abs(q);
}

double temperatureUnmet(const VertexProperties& unit, double t) {
    const double target = unit.current_requested_pre_temp;
    switch (unit.current_mode) {
        case AirconRequestedMode::Cooling: return std::max(0.0, t - target);
        case AirconRequestedMode::Heating: return std::max(0.0, target - t);
        case AirconRequestedMode::Auto: return std::abs(t - target);
        default: return 0.0;
    }
}

} // namespace

AirconController::HeatOutputs AirconController::collectHeatOutputs(
    ThermalNetwork& network, const FlowRateMap& flows, OutputTrace trace) const {
    const auto& keys = getAirconKeys();
    const size_t n = keys.size();
    HeatOutputs out{std::vector<double>(n), std::vector<double>(n), std::vector<double>(n)};
    forEachOutputUnit(keys, network, [&](size_t i, const VertexProperties& unit) {
        if (!unit.on) return;
        if (aircon::humidity_control::idealRoomLoad(unit)) {
            out.sensible[i] = idealSensibleOutput(unit);
            const double latent = unit.aircon_step.required_latent_w;
            out.latent[i] = std::isfinite(latent) ? std::max(0.0, latent) : 0.0;
            return;
        }
        // 出力では確定した状態を読むだけで、吹出湿度をグラフへ書き戻さない。
        const auto context = prepareRuntimeContext(keys[i], network, unit, flows);
        const auto loads = aircon::latent::estimateLatentProcess(
            context.validData, context.operationMode, context.heatCapacity, context.airFlowRate,
            unit, moistEnthalpyEnabled_);
        out.sensible[i] = loads.sensibleHeatCapacity;
        out.latent[i] = loads.latentHeatCapacity;
        out.reheat[i] = loads.reheatCapacity;
    }, trace, "sensibleHeatCapacity,latentHeatCapacity,reheatCapacity");
    return out;
}

AirconController::RoomOutputs AirconController::collectRoomOutputs(ThermalNetwork& network, OutputTrace trace) const {
    const auto& keys = getAirconKeys();
    const size_t n = keys.size();
    RoomOutputs out{std::vector<double>(n), std::vector<double>(n), std::vector<double>(n)};
    forEachOutputUnit(keys, network, [&](size_t i, const VertexProperties& unit) {
        const auto& room = controlRoom(network, i, unit.set_node);
        const double rh = 100.0 * archenv::STANDARD_ATMOSPHERIC_PRESSURE * room.current_x /
            (0.622 + room.current_x) / archenv::saturation_vapor_pressure(room.current_t);
        out.relativeHumidity[i] = rh;
        if (unit.current_mode == AirconRequestedMode::Cooling && std::isfinite(unit.current_pre_rh))
            out.humidityUnmet[i] = std::max(0.0, rh - unit.current_pre_rh);
        out.temperatureUnmet[i] = temperatureUnmet(unit, room.current_t);
    }, trace, "roomRelativeHumidity,humidityUnmet,temperatureUnmet");
    return out;
}

std::optional<std::vector<double>> AirconController::tryCollectAirconDataValues(
    ThermalNetwork& network, const FlowRateMap& flows, const std::string& key) const {
    if (key == "sensibleHeatCapacity") return collectHeatOutputs(network, flows).sensible;
    if (key == "latentHeatCapacity") return collectHeatOutputs(network, flows).latent;
    if (key == "reheatCapacity") return collectHeatOutputs(network, flows).reheat;
    if (key == "roomRelativeHumidity") return collectRoomOutputs(network).relativeHumidity;
    if (key == "humidityUnmet") return collectRoomOutputs(network).humidityUnmet;
    if (key == "temperatureUnmet") return collectRoomOutputs(network).temperatureUnmet;

    const bool flow = key == "flow";
    const bool inlet = key == "inTemp";
    if (!flow && !inlet && key != "airconTemp") return std::nullopt;
    const auto& keys = getAirconKeys();
    std::vector<double> values(keys.size());
    forEachOutputUnit(keys, network, [&](size_t i, const VertexProperties& unit) {
        if (flow) {
            values[i] = aircon::network_utils::getAirconProcessFlowRate(flows, unit.in_node, unit.key);
            return;
        }
        if (inlet && unit.in_node.empty()) return;
        double t = 0.0;
        if (aircon::network_utils::tryGetTempFromThermalNetwork(network, inlet ? unit.in_node : unit.key, t))
            values[i] = t;
    });
    return values;
}

std::vector<double> AirconController::collectAirconDataValues(
    ThermalNetwork& network, const FlowRateMap& flows, const std::string& key) const {
    if (auto values = tryCollectAirconDataValues(network, flows, key)) return std::move(*values);
    const auto& keys = getAirconKeys();
    for (const auto& name : keys) (void)network.getNode(name);
    return std::vector<double>(keys.size());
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

void AirconController::beginOnOffDurationTimestep(const ThermalNetwork& thermalNetwork) const {
    const auto& keys = getAirconKeys();
    for (std::size_t unitIndex = 0; unitIndex < keys.size(); ++unitIndex) {
        const auto& airconKey = keys[unitIndex];
        const auto& nodeProps = thermalNetwork.getGraph()[unitVertex(thermalNetwork, unitIndex)];
        warm_.onOffDurationBeganOn[airconKey] = nodeProps.on;
        aircon::onoff::beginTimestepDuration(warm_.onOffDuration[airconKey]);
    }
}

void AirconController::endOnOffDurationTimestep(const ThermalNetwork& thermalNetwork) const {
    const auto& keys = getAirconKeys();
    for (std::size_t unitIndex = 0; unitIndex < keys.size(); ++unitIndex) {
        const auto& airconKey = keys[unitIndex];
        const auto& nodeProps = thermalNetwork.getGraph()[unitVertex(thermalNetwork, unitIndex)];
        const bool beganOn = warm_.onOffDurationBeganOn[airconKey];
        aircon::onoff::endTimestepDuration(warm_.onOffDuration[airconKey], beganOn, nodeProps.on);
    }
}

void AirconController::applyPreset(ThermalNetwork& thermalNetwork,
                                   std::ostream& logs,
                                   bool predictStart,
                                   std::uint32_t minOffTimesteps) const {
    auto& graph = thermalNetwork.getGraph();
    warm_.startedOff.clear();
    // 順序を決定的にしてログ/挙動の再現性を上げる
    const auto& keys = getAirconKeys();
    for (std::size_t unitIndex = 0; unitIndex < keys.size(); ++unitIndex) {
        const auto& airconKey = keys[unitIndex];
        auto& nodeProps = thermalNetwork.getGraph()[unitVertex(thermalNetwork, unitIndex)];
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
                const auto minimum = aircon::onoff::resolveMinOffTimesteps(
                    nodeProps.min_off_timesteps, minOffTimesteps);
                const auto duration = warm_.onOffDuration.find(airconKey);
                const bool lockedOff = !nodeProps.on && duration != warm_.onOffDuration.end() &&
                    duration->second.stepsInCurrentState < minimum;
                nodeProps.on = !lockedOff;
            }
            // スケジュール起動（OFF→運転）で前時刻の室温がすでに設定を満たすなら、ON と仮定した
            // 計算はほぼ取り消される。OFF から解き始め、要否は controlAllAircons が判定する。
            if (predictStart && firstOrWasOff && it != warm_.lastAppliedMode.end() &&
                startsSatisfied(thermalNetwork, nodeProps)) {
                nodeProps.on = false;
                warm_.startedOff.insert(airconKey);
            }
        }
        // The schedule can change on after node initialization. The first
        // trial must expose the same state to the thermal and retry solvers.
        nodeProps.aircon_control_state = nodeProps.on
            ? AirconControlState::SetpointControlled : AirconControlState::Off;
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
