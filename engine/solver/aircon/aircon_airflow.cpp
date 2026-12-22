#include "aircon/aircon_airflow.h"

#include "aircon/aircon_capacity.h"
#include "aircon/hvac_options.h"
#include "aircon/aircon_operation_mode.h"
#include "network/thermal_network.h"
#include "types/aircon_control_state.h"
#include "utils/utils.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

bool aircon::airflow::refineDuctFan() {
    return DuctOptions{}.refine();
}

namespace {

double fanTrialTolerance(double request) {
    return std::max(1e-5, aircon::airflow::kFanTrialRatioTol * request);
}

inline std::optional<double> readSpecPositive(const nlohmann::json& spec,
                                              const std::string& key1,
                                              const std::string& key2,
                                              const std::string& key3) {
    if (!spec.is_object()) return std::nullopt;
    auto it1 = spec.find(key1);
    if (it1 == spec.end() || !it1->is_object()) return std::nullopt;
    auto it2 = it1->find(key2);
    if (it2 == it1->end() || !it2->is_object()) return std::nullopt;
    auto it3 = it2->find(key3);
    if (it3 == it2->end() || !it3->is_number()) return std::nullopt;
    const double v = it3->get<double>();
    if (!std::isfinite(v) || !(v > 0.0)) return std::nullopt;
    return v;
}

} // namespace

namespace aircon::airflow {

bool isDuctCentralModel(const VertexProperties& nodeProps) {
    return toLowerCopy(nodeProps.model) == "duct_central";
}

bool updateDuctCentralCircuitFixedFlows(VentilationNetwork& ventNetwork,
                                        const std::string& inNode,
                                        const std::string& airconNode,
                                        double targetFlowM3s,
                                        double flowTolM3s) {
    if (airconNode.empty()) return false;
    auto& graph = ventNetwork.getGraph();
    const double q = std::max(0.0, targetFlowM3s);
    // 目標 0 への極小残差は更新しない（0.00→0.00 の再計算ループ防止）。

    struct Cand {
        Graph::edge_descriptor edge;
        std::string source;
        std::string target;
        std::string subtype;
    };
    std::vector<Cand> cands;
    bool anyAirconSubtype = false;
    for (auto e : boost::make_iterator_range(boost::edges(graph))) {
        auto& edge = graph[e];
        if (edge.type != "fixed_flow") continue;
        const std::string source = graph[boost::source(e, graph)].key;
        const std::string target = graph[boost::target(e, graph)].key;
        if (source != airconNode && target != airconNode) continue;
        Cand c;
        c.edge = e;
        c.source = source;
        c.target = target;
        c.subtype = edge.subtype;
        if (c.subtype == "aircon") anyAirconSubtype = true;
        cands.push_back(std::move(c));
    }

    bool hasForwardIntake = false;
    for (const auto& c : cands) {
        if (anyAirconSubtype && c.subtype != "aircon") continue;
        if (c.source == inNode && c.target == airconNode) {
            hasForwardIntake = true;
            break;
        }
    }

    bool updated = false;
    for (const auto& c : cands) {
        if (anyAirconSubtype && c.subtype != "aircon") continue;

        bool apply = false;
        double desired = 0.0;
        if (!inNode.empty() && c.source == inNode && c.target == airconNode) {
            // 還気: in -> 空調
            desired = q;
            apply = true;
        } else if (!inNode.empty() && c.source == airconNode && c.target == inNode && !hasForwardIntake) {
            // 還気が逆向き枝だけのとき: 空調 -> in の負号で吸込にする
            desired = -q;
            apply = true;
        } else if (c.source == airconNode) {
            // 吹出: 空調 -> out（in == out のループも含む）
            desired = q;
            apply = true;
        } else if (c.target == airconNode) {
            // 吹出が逆向きに格納されているとき: out -> 空調 の負号で吹出にする
            desired = -q;
            apply = true;
        }
        if (!apply) continue;

        auto& edge = graph[c.edge];
        if (std::abs(desired) <= 0.0 && std::abs(edge.current_vol) < kAbsFlowMatchM3s) continue;
        if (std::abs(edge.current_vol - desired) <= flowTolM3s) continue;
        edge.current_vol = desired;
        edge.flow_rate = desired;
        updated = true;
    }
    return updated;
}

namespace {

void ensureFanRatedCurve(EdgeProperties& edge) {
    if (edge.fan_curve_rated) return;
    edge.p_max_rated = edge.p_max;
    edge.p1_rated = edge.p1;
    edge.q_max_rated = edge.q_max;
    edge.q1_rated = edge.q1;
    edge.fan_curve_rated = true;
}

} // namespace

bool ductNewtonEnabled() {
    return DuctOptions{}.useNewton();
}

bool ductCoolingLimitEnabled() {
    const DuctOptions options;
    return options.limit(options.cooling);
}

bool ductHeatingLimitEnabled() {
    const DuctOptions options;
    return options.limit(options.heating);
}

void applyFanAffinity(EdgeProperties& edge, double speedRatio) {
    const double lambda = std::clamp(speedRatio, 0.0, 1.0);
    // λ=0 でも piecewise の p_max>0 を保つ。流量側は 0 なので風は出ない。
    constexpr double kShutoffP = 1e-6;
    if (!(lambda > 0.0)) {
        edge.q_max = 0.0;
        edge.q1 = 0.0;
        edge.p_max = kShutoffP;
        edge.p1 = 0.0;
        return;
    }
    const double lambda2 = lambda * lambda;
    edge.q_max = lambda * edge.q_max_rated;
    edge.q1 = lambda * edge.q1_rated;
    edge.p_max = std::max(kShutoffP, lambda2 * edge.p_max_rated);
    edge.p1 = std::min(lambda2 * edge.p1_rated, edge.p_max);
}

bool updateDuctCentralFanAffinity(VentilationNetwork& ventNetwork,
                                  const VertexProperties& nodeProps,
                                  OperationMode operationMode,
                                  const std::string& airconNode,
                                  double targetFlowM3s,
                                  double ratioTol,
                                  bool* fanPresent,
                                  FanSpeedUpdate update,
                                  HeatingFanSpeedSearch* search,
                                  FanSpeedFixedPoint* fixedPoint) {
    if (fanPresent) *fanPresent = false;
    if (airconNode.empty()) return false;

    auto& graph = ventNetwork.getGraph();
    std::vector<Graph::edge_descriptor> fans;
    for (auto e : boost::make_iterator_range(boost::edges(graph))) {
        auto& edge = graph[e];
        if (edge.type != "fan" || edge.subtype != "aircon") continue;
        const std::string source = graph[boost::source(e, graph)].key;
        const std::string target = graph[boost::target(e, graph)].key;
        if (source != airconNode && target != airconNode) continue;
        fans.push_back(e);
    }
    if (fans.empty()) return false;
    if (fanPresent) *fanPresent = true;

    const auto vDsgn = readSpecPositive(nodeProps.ac_spec, "V_inner", modeKey(operationMode), "dsgn");
    double lambda = 0.0;
    if (vDsgn && *vDsgn > 0.0) {
        lambda = std::clamp(std::max(0.0, targetFlowM3s) / *vDsgn, 0.0, 1.0);
    }

    // The outer correction compares the solved fan curve with the load command.
    // The beta trial uses a relative tolerance at low load; the caller
    // may require a stricter final curve match.
    const bool finalCommand = update == FanSpeedUpdate::Damped && ratioTol <= kFanRatioTol;
    const bool refine = update == FanSpeedUpdate::Damped && refineDuctFan() &&
        vDsgn && fans.size() == 1 && lambda > 0.0;
    if (refine) {
        ratioTol = std::min(ratioTol, fanTrialTolerance(lambda));
    }

    bool updated = false;
    for (auto e : fans) {
        auto& edge = graph[e];
        ensureFanRatedCurve(edge);
        if (search && fans.size() == 1 && vDsgn && edge.q_max_rated > 0.0) {
            const double speed = edge.q_max / edge.q_max_rated;
            const auto next = search->numericalRecoveryActive()
                ? std::optional<double>{search->proposeNumericalSpeed(speed, lambda, ratioTol)}
                : search->proposeSpeed(speed, lambda, nodeProps.aircon_step.aircon_min_process_hold);
            if (next) {
                if (*next == speed) return false;
                applyFanAffinity(edge, *next);
                return true;
            }
        }
        EdgeProperties desired = edge;
        applyFanAffinity(desired, lambda);
        const double qScale = std::max({edge.q_max_rated, edge.q_max, desired.q_max, 1e-6});
        const double pScale = std::max({edge.p_max_rated, edge.p_max, desired.p_max, 1e-6});
        if (update == FanSpeedUpdate::IncreaseOnly && desired.q_max <= edge.q_max + ratioTol * qScale) continue;
        // A final regular load command is a relative fan-speed residual,
        // not an absolute difference measured against the rated flow.
        // At part load the former absolute tolerance can admit an order
        // of magnitude larger relative error. Keep a small absolute
        // numerical floor; never exceed the caller's existing tolerance.
        // Predictor and numerically rejected-point continuation keep their
        // own trial tolerances; this path uses only an accepted PTX load.
        constexpr double finalCommandRelativeTol = 1e-6;
        constexpr double finalCommandAbsoluteTol = 1e-7;
        const double commandTol = finalCommand
            ? std::min(ratioTol, std::max(finalCommandAbsoluteTol, finalCommandRelativeTol * lambda))
            : ratioTol;
        const bool same =
            std::abs(edge.q_max - desired.q_max) <= commandTol * qScale &&
            std::abs(edge.q1 - desired.q1) <= commandTol * qScale &&
            std::abs(edge.p_max - desired.p_max) <= commandTol * pScale &&
            std::abs(edge.p1 - desired.p1) <= commandTol * pScale;
        if (same) continue;
        const double currentLambda = edge.q_max_rated > 0.0
            ? std::clamp(edge.q_max / edge.q_max_rated, 0.0, 1.0) : lambda;
        // 風量依存の負荷へ一度で追従すると二周期になりうる。
        // 目標そのものへの残差で判定し、次の速度だけを割線法（無ければ中点）で決める。
        double next = lambda;
        if (update == FanSpeedUpdate::Damped) {
            next = fixedPoint && fans.size() == 1
                ? fixedPoint->next(currentLambda, lambda, nodeProps.aircon_step.aircon_min_process_hold)
                : 0.5 * (currentLambda + lambda);
        }
        applyFanAffinity(edge, next);
        updated = true;
    }
    return updated;
}

bool applyDuctCentralTargetFlow(VentilationNetwork& ventNetwork,
                                const VertexProperties& nodeProps,
                                OperationMode operationMode,
                                double targetFlowM3s,
                                const DuctCentralFlowWrite& write) {
    bool fan = false;
    bool changed = updateDuctCentralFanAffinity(ventNetwork, nodeProps, operationMode,
        nodeProps.key, targetFlowM3s, write.ratioTol, &fan, write.fanUpdate, write.search, write.fixedPoint);
    if (write.fanPresent) *write.fanPresent = fan;
    if (fan) return changed;
    if (write.requireIntakeForFixedFlow && nodeProps.in_node.empty()) return changed;
    if (write.increaseFixedFlowAbove &&
        !(targetFlowM3s > *write.increaseFixedFlowAbove + write.fixedFlowTolM3s))
        return changed;
    return updateDuctCentralCircuitFixedFlows(
        ventNetwork, nodeProps.in_node, nodeProps.key, targetFlowM3s, write.fixedFlowTolM3s);
}

bool applyDuctCentralTargetFlow(VentilationNetwork& ventNetwork,
                                const VertexProperties& nodeProps,
                                OperationMode operationMode,
                                double targetFlowM3s,
                                double ratioTol,
                                double fixedFlowTolM3s,
                                bool* fanPresent,
                                FanSpeedUpdate update,
                                HeatingFanSpeedSearch* search) {
    DuctCentralFlowWrite write;
    write.ratioTol = ratioTol;
    write.fixedFlowTolM3s = fixedFlowTolM3s;
    write.fanPresent = fanPresent;
    write.fanUpdate = update;
    write.search = search;
    return applyDuctCentralTargetFlow(ventNetwork, nodeProps, operationMode, targetFlowM3s, write);
}

bool retryHeatingFan(VentilationNetwork& ventNetwork,
                     const Graph& thermalGraph,
                     double maximumTemperature,
                     HeatingFanSpeedSearch& search,
                     std::ostream& logs,
                     const std::string* driftingOutlet) {
    if (!search.ownsSpeed()) return false;
    auto& ventGraph = ventNetwork.getGraph();
    for (auto v : boost::make_iterator_range(boost::vertices(thermalGraph))) {
        const auto& node = thermalGraph[v];
        if (node.getTypeCode() != VertexProperties::TypeCode::Aircon ||
            !isDuctCentralModel(node) || !node.on ||
            node.current_mode != AirconRequestedMode::Heating ||
            node.aircon_control_state != AirconControlState::SetpointControlled ||
            !std::isfinite(node.current_t) || (!driftingOutlet && node.current_t <= maximumTemperature) ||
            !std::isfinite(node.required_heat_w) || node.required_heat_w <= 0.0) continue;

        for (auto e : boost::make_iterator_range(boost::edges(ventGraph))) {
            auto& fan = ventGraph[e];
            if (fan.type != "fan" || fan.subtype != "aircon" ||
                !fan.fan_curve_rated || !(fan.q_max_rated > 0.0)) continue;
            if (ventGraph[boost::source(e, ventGraph)].key != node.key &&
                ventGraph[boost::target(e, ventGraph)].key != node.key) continue;

            // The fan can be on the return side, with a separate pressure
            // loss branch from the unit to its supply outlet.
            if (driftingOutlet) {
                if (!fan.current_enabled) continue;
                const auto edges = boost::make_iterator_range(boost::edges(ventGraph));
                const bool outletMatches = std::any_of(edges.begin(), edges.end(), [&](auto duct) {
                    return ventGraph[duct].subtype == "aircon" && ventGraph[duct].current_enabled &&
                        ventGraph[boost::source(duct, ventGraph)].key == node.key &&
                        ventGraph[boost::target(duct, ventGraph)].key == *driftingOutlet;
                });
                if (!outletMatches) continue;
            }

            const double rejected = fan.q_max / fan.q_max_rated;
            const auto next = search.rejectTrialSpeed(rejected);
            if (!next) return false;
            applyFanAffinity(fan, *next);
            const char* reason = driftingOutlet ? "吹出温度の変化拡大" : "過熱";
            writeDomainLog(logs, "空調", node.key + " 暖房ファン速度候補を" + reason + "で棄却: " +
                std::to_string(rejected) + " -> " + std::to_string(*next) +
                ", T_C=" + std::to_string(node.current_t));
            return true;
        }
    }
    return false;
}

bool oppositeModeOutlet(const VertexProperties& unit, double t, double low, double high) {
    if (!unit.on || !std::isfinite(t) || unit.control_mode != AirconControlMode::TemperaturePriority ||
        unit.aircon_control_state != AirconControlState::SetpointControlled || !isDuctCentralModel(unit))
        return false;
    return (unit.current_mode == AirconRequestedMode::Heating && t < low) ||
           (unit.current_mode == AirconRequestedMode::Cooling && t > high);
}

std::string oppositeModeOutletAircon(const ThermalNetwork& thermal,
                                     const VentilationNetwork& ventilation,
                                     double temperatureAbsMin,
                                     double temperatureAbsMax) {
    const auto& graph = thermal.getGraph();
    const auto& ducts = ventilation.getGraph();
    for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
        const auto& unit = graph[v];
        if (unit.getTypeCode() != VertexProperties::TypeCode::Aircon || !unit.on) continue;
        const auto oppositeExtreme = [&](const auto& node) {
            return node.calc_t && oppositeModeOutlet(unit,node.current_t,temperatureAbsMin,temperatureAbsMax);
        };
        if (oppositeExtreme(unit)) return unit.key;

        const auto source = ventilation.getKeyToVertex().find(unit.key);
        if (source == ventilation.getKeyToVertex().end()) continue;
        for (auto edge : boost::make_iterator_range(boost::out_edges(source->second, ducts))) {
            if (ducts[edge].subtype != "aircon" || !ducts[edge].current_enabled) continue;
            const auto outlet = thermal.getKeyToVertex().find(ducts[boost::target(edge, ducts)].key);
            if (outlet != thermal.getKeyToVertex().end() && oppositeExtreme(graph[outlet->second]))
                return unit.key;
        }
    }
    return {};
}

bool HeatSpeedTrial::coupledFanEnabled() {
    return DuctOptions{}.coupled();
}

namespace {
const VertexProperties* singleSpeedTrialUnit(const Graph& thermal) {
    const VertexProperties* unit = nullptr;
    for (auto v : boost::make_iterator_range(boost::vertices(thermal))) {
        if (thermal[v].getTypeCode() != VertexProperties::TypeCode::Aircon) continue;
        if (unit) return nullptr;
        unit = &thermal[v];
    }
    if (!unit || !unit->on || !isDuctCentralModel(*unit) || unit->set_node.empty() ||
        unit->aircon_control_state != AirconControlState::SetpointControlled ||
        unit->control_mode != AirconControlMode::TemperaturePriority ||
        unit->aircon_step.aircon_flow_unmet_boost ||
        unit->current_pre_temp != unit->current_requested_pre_temp ||
        !std::isfinite(unit->required_heat_w)) return nullptr;
    return unit;
}

EdgeProperties* singleSpeedTrialFan(Graph& g, const VertexProperties& n) {
    EdgeProperties* fan = nullptr;
    for (auto e : boost::make_iterator_range(boost::edges(g))) {
        if (g[e].type != "fan" || g[e].subtype != "aircon") continue;
        if (g[boost::source(e,g)].key != n.key && g[boost::target(e,g)].key != n.key) continue;
        if (fan) return nullptr;
        fan = &g[e];
    }
    if (!fan || !fan->fan_curve_rated || !(fan->q_max_rated > 0)) return nullptr;
    return fan;
}

double minimumProcessHeatW(const VertexProperties& node, OperationMode mode) {
    if (const auto* spec = node.getAirconSpec()) {
        if (const auto q = spec->getMinProcess(modeKey(mode))) return *q * 1000.0;
    }
    return 0.0;
}
} // namespace

bool HeatSpeedTrial::correct(VentilationNetwork& ventilation, const Graph& thermal,
                             HeatingFanSpeedSearch* search) {
    // Eliminate pressure and temperature at the current speed, then solve
    // s - clamp(Qreq(s)/Qrtd, floor, 1) = 0. Never accept a trial here.
    if (passes >= (refineDuctFan() ? 3 : 2) || (search && search->ownsSpeed())) return false;
    const auto* unit = singleSpeedTrialUnit(thermal);
    if (!unit) return false;
    const auto& n = *unit;
    const bool aligned = (n.current_mode == AirconRequestedMode::Heating && n.required_heat_w > 0) ||
                         (n.current_mode == AirconRequestedMode::Cooling && n.required_heat_w < 0);
    // A remote return can reverse the initial load at full speed. Only
    // trial a reduction if both signs give the same minimum flow target.
    if (!aligned && (lateCorrection || !startup || passes || n.required_heat_w == 0 ||
        (n.current_mode != AirconRequestedMode::Heating &&
         n.current_mode != AirconRequestedMode::Cooling))) return false;
    const auto mode = operationModeFromRequested(n.current_mode);
    const auto design = readSpecPositive(n.ac_spec, "V_inner", modeKey(mode), "dsgn");
    if (!design) return false;
    const auto basis = selectFlowHeatBasis(n, mode, std::abs(n.required_heat_w), n.current_requested_pre_temp);
    if (basis.heatW != std::abs(n.required_heat_w)) return false;
    const double minimum = minimumProcessHeatW(n, mode);
    bool floor = false;
    const auto target = computeTargetFlowFromProcessedHeat(n, mode, basis.heatW, n.vol_zero, minimum, &floor);
    if (!target || !std::isfinite(*target) || *target < kAbsFlowSnapM3s) return false;
    auto* fan = singleSpeedTrialFan(ventilation.getGraph(), n);
    if (!fan) return false;
    const double speed = fan->q_max / fan->q_max_rated;
    if (!aligned && !allowOppositeFloor(startup, passes, floor, speed)) return false;
    const double request = *target / *design;
    if (!(speed <= 1 && request > 0)) return false;
    const bool refine = refineDuctFan();
    if (aligned && coupledFanEnabled()) {
        const double tol = fanTrialTolerance(request);
        // Large late reductions can undo a safety increase and start a
        // two-cycle near minimum output. Leave them to the outer search.
        if (lateCorrection && speed - request > 10 * tol) return false;
        if (std::abs(speed - request) <= tol &&
            std::abs(speed * speed - request * request) <= tol) return false;
        if (request - speed > kFanTrialRatioTol) return false;
    } else if (refine && aligned && speed < request) {
        // Only small upward corrections left by the ordinary safety predictor.
        if (request - speed <= fanTrialTolerance(request) || request - speed > kFanTrialRatioTol) return false;
    } else if (speed - request <= (refine ? fanTrialTolerance(request) : kFanTrialRatioTol)) {
        return false;
    }
    const double trial = root.next(speed, request, floor, true);
    if (speed < request) {
        if (!(trial > speed && trial <= request)) return false;
    } else if (!(trial < speed && trial >= (floor ? request : 0.9 * request))) return false;
    applyFanAffinity(*fan, trial);
    ++passes;
    return true;
}

static bool eligibleAirflowIncrease(const VertexProperties& node, HeatingFanSpeedSearch* search) {
    if (node.getTypeCode() != VertexProperties::TypeCode::Aircon || !node.on ||
        !isDuctCentralModel(node) || node.current_mode == AirconRequestedMode::Off ||
        node.set_node.empty() ||
        node.aircon_control_state == AirconControlState::CapacityLimited) {
        return false;
    }
    if (search && node.current_mode == AirconRequestedMode::Heating && search->ownsSpeed()) {
        return false;
    }
    return true;
}

static bool increaseAirflowToward(VentilationNetwork& ventNetwork, const VertexProperties& node,
                                 OperationMode mode, double target, HeatingFanSpeedSearch* search) {
    double currentFlow = 0.0;
    if (!node.in_node.empty()) {
        const auto& vg = ventNetwork.getGraph();
        for (auto e : boost::make_iterator_range(boost::edges(vg))) {
            const auto& source = vg[boost::source(e, vg)].key;
            const auto& dest = vg[boost::target(e, vg)].key;
            if (vg[e].type == "fixed_flow" &&
                ((source == node.in_node && dest == node.key) ||
                 (source == node.key && dest == node.in_node))) {
                currentFlow = std::max(currentFlow, std::abs(vg[e].current_vol));
            }
        }
    }
    bool fanPresent = false;
    DuctCentralFlowWrite write;
    write.ratioTol = kFanTrialRatioTol;
    write.fixedFlowTolM3s = std::max(kMinCircuitFlowTolM3s, kFanTrialRatioTol * std::max(currentFlow, target));
    write.fanUpdate = FanSpeedUpdate::IncreaseOnly;
    write.fanPresent = &fanPresent;
    write.requireIntakeForFixedFlow = true;
    write.increaseFixedFlowAbove = currentFlow;
    bool changed = applyDuctCentralTargetFlow(ventNetwork, node, mode, target, write);
    if (!changed) return false;
    if (fanPresent && search && node.current_mode == AirconRequestedMode::Heating) {
        search->recordPredictorIncrease();
    }
    return true;
}

bool increaseAirflowForDemand(VentilationNetwork& ventNetwork, const VertexProperties& node,
                              double demand, std::ostream& logs, bool logEnabled,
                              HeatingFanSpeedSearch* search) {
    if (!eligibleAirflowIncrease(node,search) || !std::isfinite(demand) || demand == 0.0)
        return false;
    const OperationMode mode =
        node.current_mode == AirconRequestedMode::Auto
            ? (demand > 0.0 ? OperationMode::Heating : OperationMode::Cooling)
            : operationModeFromRequested(node.current_mode);
    // Humidistat modes alter cooling only; heating still needs the same
    // airflow recovery when its load rises from a low-speed state.
    // ideal_room_load は機器風量を使わないので冷暖とも除外する。
    if (idealRoomLoadControlMode(node.control_mode)) return false;
    const bool humidityControl = humidityControlMode(node.control_mode);
    if (!isHeating(mode) && humidityControl) return false;
    if ((isHeating(mode) && demand < 0.0) ||
        (!isHeating(mode) && demand > 0.0)) return false;
    // Use a supplied sensible load; numerical rejection is a separate
    // operation and never enters this load-to-flow mapping.
    std::string source;
    const auto maxHeat = aircon::capacity::resolveMaxHeatCapacity(node, mode, source);
    const double heat = maxHeat ? std::min(std::abs(demand), *maxHeat) : std::abs(demand);
    const double minProcessW = minimumProcessHeatW(node, mode);
    const auto target = computeTargetFlowFromProcessedHeat(
        node, mode, heat, node.vol_zero, minProcessW);
    if (!target || !std::isfinite(*target)) return false;
    if (!increaseAirflowToward(ventNetwork,node,mode,*target,search)) return false;
    if (logEnabled) {
        writeDomainLog(logs, "空調", node.key +
            " 空調風量先行補正: Qreq=" + std::to_string(demand) +
            " W, target=" + std::to_string(*target) +
            " m3/s; 温度候補を破棄して圧力・温度を再計算");
    }
    return true;
}


bool increaseAirflowForNumericalRetry(VentilationNetwork& ventNetwork, const VertexProperties& node,
                                      std::ostream& logs, bool logEnabled,
                                      HeatingFanSpeedSearch* search) {
    if (!eligibleAirflowIncrease(node,search) || idealRoomLoadControlMode(node.control_mode))
        return false;
    if (node.current_mode != AirconRequestedMode::Heating &&
        node.current_mode != AirconRequestedMode::Cooling) return false;
    const auto mode = operationModeFromRequested(node.current_mode);
    if (!isHeating(mode) && humidityControlMode(node.control_mode)) return false;
    // Rated airflow is only a bounded search point, not a heat-demand
    // estimate or an accepted fan command. A successful PTX trial must
    // still pass the ordinary sensible-load fan control and all balances.
    const auto target = readSpecPositive(node.ac_spec,"V_inner",modeKey(mode),"dsgn");
    if (!target) return false;
    if (search) {
        if (auto* fan = singleSpeedTrialFan(ventNetwork.getGraph(),node)) {
            const double speed = fan->q_max/fan->q_max_rated;
            const auto next = search->rejectNumericalSpeed(speed);
            if (!next || *next == speed) return false;
            applyFanAffinity(*fan,*next);
            if (logEnabled)
                writeDomainLog(logs,"空調",node.key +
                    " PTX numerical fan continuation: rejected=" + std::to_string(speed) +
                    " next=" + std::to_string(*next));
            return true;
        }
    }
    if (!increaseAirflowToward(ventNetwork,node,mode,*target,search)) return false;
    if (logEnabled)
        writeDomainLog(logs,"空調",node.key +
            " PTX numerical fan probe: target=" + std::to_string(*target) + " m3/s");
    return true;
}

bool increaseAirflowForCoupledSolve(VentilationNetwork& ventNetwork,
                                       const Graph& thermalGraph,
                                       std::ostream& logs,
                                       bool logEnabled, HeatingFanSpeedSearch* search) {
    bool updated = false;
    for (auto v : boost::make_iterator_range(boost::vertices(thermalGraph))) {
        const auto& node = thermalGraph[v];
        updated |= increaseAirflowForDemand(ventNetwork,node,node.required_heat_w,logs,logEnabled,search);
    }
    return updated;
}

FlowHeatBasis selectFlowHeatBasis(const VertexProperties& nodeProps,
                                  OperationMode operationMode,
                                  double measuredHeatW,
                                  double controlledRoomTemp,
                                  bool previouslyUnmetBoost) {
    FlowHeatBasis basis;
    basis.heatW = measuredHeatW;
    const bool heatingDemand =
        isHeating(operationMode) &&
        std::isfinite(nodeProps.current_requested_pre_temp) &&
        std::isfinite(controlledRoomTemp);
    const bool coolingDemand =
        !isHeating(operationMode) &&
        std::isfinite(nodeProps.current_requested_pre_temp) &&
        std::isfinite(controlledRoomTemp);
    const double tSet = nodeProps.current_requested_pre_temp;
    const bool heatingEnter =
        heatingDemand && (controlledRoomTemp < tSet - kUnmetEnterK);
    const bool heatingHold = heatingDemand && previouslyUnmetBoost &&
                             (controlledRoomTemp < tSet - kUnmetExitK);
    const bool coolingEnter =
        coolingDemand && (controlledRoomTemp > tSet + kUnmetEnterK);
    const bool coolingHold = coolingDemand && previouslyUnmetBoost &&
                             (controlledRoomTemp > tSet + kUnmetExitK);
    const bool heatingUnmet = heatingEnter || heatingHold;
    const bool coolingUnmet = coolingEnter || coolingHold;
    basis.unmetBoost = heatingUnmet || coolingUnmet;
    const bool capacityLimited =
        nodeProps.aircon_control_state == AirconControlState::CapacityLimited;
    const bool setpointHeld = nodeProps.on && !nodeProps.set_node.empty() &&
                               !capacityLimited && !heatingUnmet && !coolingUnmet;
    basis.exogenous = capacityLimited || heatingUnmet || coolingUnmet || setpointHeld;

    std::string maxSource;
    const auto qMax = aircon::capacity::resolveMaxHeatCapacity(nodeProps, operationMode, maxSource);
    if (capacityLimited || heatingUnmet || coolingUnmet) {
        if (qMax) {
            basis.heatW = *qMax;
            basis.label = capacityLimited ? "能力上限" : "未達→能力上限";
        }
    } else if (setpointHeld) {
        if (std::isfinite(nodeProps.required_heat_w)) {
            basis.heatW = std::abs(nodeProps.required_heat_w);
            if (qMax && basis.heatW > *qMax) basis.heatW = *qMax;
            basis.label = "設定維持負荷";
        } else if (qMax) {
            basis.heatW = *qMax;
            basis.label = "設定固定→能力上限";
        }
    }
    return basis;
}

std::optional<double> computeTargetFlowFromProcessedHeat(const VertexProperties& nodeProps,
                                                         OperationMode operationMode,
                                                         double processedHeatW,
                                                         double zeroLoadFlowM3s,
                                                         double minProcessHeatW,
                                                         bool* heldAtMinimum) {
    if (heldAtMinimum) *heldAtMinimum = false;
    const auto qRtdkW = readSpecPositive(nodeProps.ac_spec, "Q", modeKey(operationMode), "rtd");
    const auto vDsgn = readSpecPositive(nodeProps.ac_spec, "V_inner", modeKey(operationMode), "dsgn");
    if (!qRtdkW || !vDsgn) {
        return std::nullopt;
    }

    const double qRtdW = (*qRtdkW) * 1000.0;
    if (!(qRtdW > 0.0)) {
        return std::nullopt;
    }
    // 負荷 0 は零負荷風量（既定 0）。正の負荷は原則線形。
    // 最低能力は風量の下限。ON/OFF用のホールドで上限まで固定しない。
    // 生の必要負荷を残し、下限の前後で連続な風量則を使う。
    if (!(processedHeatW > 0.0)) {
        const double v0 = std::isfinite(zeroLoadFlowM3s) ? std::max(0.0, zeroLoadFlowM3s) : 0.0;
        return v0;
    }
    double heatForRatioW = processedHeatW;
    const bool holdFloor =
        std::isfinite(minProcessHeatW) && minProcessHeatW > 0.0 &&
        processedHeatW <= minProcessHeatW;
    if (holdFloor) {
        heatForRatioW = minProcessHeatW;
        if (heldAtMinimum) *heldAtMinimum = true;
    }
    const double ratio = std::clamp(heatForRatioW / qRtdW, 0.0, 1.0);
    return (*vDsgn) * ratio;
}

} // namespace aircon::airflow
