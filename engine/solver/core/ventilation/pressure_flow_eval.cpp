#include "core/ventilation/pressure_flow_eval.h"
#include "core/ventilation/flow_calculation.h"
#include "core/ventilation/mass_flow.h"
#include "core/ventilation/pressure_solver.h"
#include "network/ventilation_network.h"
#include "utils/utils.h"
#include "../archenv/include/archenv.h"

#include <boost/range/iterator_range.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

PressureFlowEval::PressureFlowEval(VentilationNetwork& network, std::ostream& logFile)
    : network_(network), logFile_(logFile) {}

double PressureFlowEval::calculateTotalPressure(double pressure, double temperature, double height) const {
    double rho = calculateDensity(temperature);
    return pressure - rho * archenv::GRAVITY * height;
}

PressureMap PressureFlowEval::extractPressures(const std::vector<double>& pressures,
                                            const std::vector<std::string>& nodeNames) const {
    PressureMap pressureMap;
    for (size_t i = 0; i < nodeNames.size(); ++i) {
        pressureMap[nodeNames[i]] = pressures[i];
    }

    const auto& graph = network_.getGraph();
    auto vertex_range = boost::vertices(graph);
    for (auto vertex : boost::make_iterator_range(vertex_range)) {
        const auto& properties = graph[vertex];
        if (!properties.calc_p) {
            pressureMap[properties.key] = properties.current_p;
        }
    }
    return pressureMap;
}

VertexPressures PressureFlowEval::extractVertexPressures(
        const std::vector<double>& pressures,
        const std::vector<int>& vertexToParameterIndex) const {
    const auto& graph = network_.getGraph();
    VertexPressures out(boost::num_vertices(graph), std::numeric_limits<double>::quiet_NaN());
    for (auto vertex : boost::make_iterator_range(boost::vertices(graph))) {
        const auto& properties = graph[vertex];
        if (!properties.calc_p) {
            out[vertex] = properties.current_p;
            continue;
        }
        const int index = (vertex < vertexToParameterIndex.size()) ? vertexToParameterIndex[vertex] : -1;
        if (index >= 0 && static_cast<size_t>(index) < pressures.size()) {
            out[vertex] = pressures[static_cast<size_t>(index)];
        }
    }
    return out;
}

VertexPressures PressureFlowEval::vertexPressuresFromMap(const PressureMap& pressureMap) const {
    const auto& graph = network_.getGraph();
    VertexPressures out(boost::num_vertices(graph), std::numeric_limits<double>::quiet_NaN());
    for (auto vertex : boost::make_iterator_range(boost::vertices(graph))) {
        const auto it = pressureMap.find(graph[vertex].key);
        if (it != pressureMap.end()) out[vertex] = it->second;
    }
    return out;
}

PressureMap PressureFlowEval::toPressureMap(const VertexPressures& pressures) const {
    const auto& graph = network_.getGraph();
    PressureMap out;
    for (auto vertex : boost::make_iterator_range(boost::vertices(graph))) {
        if (vertex < pressures.size()) out[graph[vertex].key] = pressures[vertex];
    }
    return out;
}

FlowBalanceMap PressureFlowEval::verifyBalance(const FlowRateMap& flowRates) const {
    FlowBalanceMap balance;

    const auto& graph = network_.getGraph();

    auto vertex_range = boost::vertices(graph);
    for (auto vertex : boost::make_iterator_range(vertex_range)) {
        balance[graph[vertex].key] = 0.0;
    }

    for (const auto& kv : flowRates) {
        const auto& edgeKey = kv.first;
        const std::string& srcName = edgeKey.first;
        const std::string& dstName = edgeKey.second;
        double q = kv.second;

        if (q == 0.0) continue;

        balance[srcName] -= q;
        balance[dstName] += q;
    }

    return balance;
}

std::optional<double> PressureFlowEval::calculateFlowForEdge(const VertexPressures& pressures, Edge edge) const {
    const auto& graph = network_.getGraph();
    auto sv = boost::source(edge, graph);
    auto tv = boost::target(edge, graph);
    if (sv >= pressures.size() || tv >= pressures.size()) {
        return std::nullopt;
    }
    const auto& edgeData = graph[edge];

    const double source_total = calculateTotalPressure(pressures[sv], graph[sv].current_t, edgeData.h_from);
    const double target_total = calculateTotalPressure(pressures[tv], graph[tv].current_t, edgeData.h_to);
    const double dp = source_total - target_total;
    if (!std::isfinite(dp)) {
        return std::nullopt;
    }
    double flow = 0.0;
    if (ventilation::flow_curve::massBalance()) {
        const double rhoK = ventilation::coefficientDensity(
            dp, calculateDensity(graph[sv].current_t), calculateDensity(graph[tv].current_t));
        flow = FlowCalculation::calculateUnifiedFlow(
            dp, edgeData, FlowCalculation::resolveFlowLaw(edgeData), rhoK);
    } else {
        flow = FlowCalculation::calculateUnifiedFlow(dp, edgeData);
    }
    if (!std::isfinite(flow)) {
        return std::nullopt;
    }
    return flow;
}

PressureFlowEval::FlowComputationResult PressureFlowEval::calculateFlowRates(
        const VertexPressures& pressures, bool keepBranchFlows) const {
    FlowComputationResult result;

    const auto& graph = network_.getGraph();
    const bool mass = ventilation::flow_curve::massBalance();
    if (keepBranchFlows) result.branchFlows.reserve(boost::num_edges(graph));
    auto edge_range = boost::edges(graph);

    for (auto edge : boost::make_iterator_range(edge_range)) {
        auto sourceVertex = boost::source(edge, graph);
        auto targetVertex = boost::target(edge, graph);

        const auto& sourceNode = graph[sourceVertex];
        const auto& targetNode = graph[targetVertex];

        auto flowOpt = calculateFlowForEdge(pressures, edge);
        if (!flowOpt) {
            result.ok = false;
            result.detail = "missing_or_nonfinite_flow:" + sourceNode.key + "->" + targetNode.key;
            writeDomainLog(logFile_, "圧力", "[ERROR] 風量評価失敗（圧力欠落または非有限） - " +
                     sourceNode.key + " → " + targetNode.key);
            result.flows.clear();
            return result;
        }

        std::pair<std::string, std::string> edgeKey = {sourceNode.key, targetNode.key};
        result.flows[edgeKey] += *flowOpt;
        if (mass) {
            result.balanceFlows[edgeKey] += *flowOpt * ventilation::massFlowRatio(
                FlowCalculation::resolveFlowLaw(graph[edge]), *flowOpt,
                calculateDensity(sourceNode.current_t), calculateDensity(targetNode.current_t));
        }
        if (keepBranchFlows && !result.branchFlows.emplace(graph[edge].unique_id, *flowOpt).second) {
            result.ok = false;
            result.detail = "duplicate_branch_id:" + graph[edge].unique_id;
            writeDomainLog(logFile_, "圧力", "[ERROR] 換気枝IDの重複: " + graph[edge].unique_id);
            return result;
        }
    }

    return result;
}

ventilation::PressureSolutionEvaluation PressureFlowEval::evaluatePressureSolution(
        const VertexPressures& pressures,
        double massBalanceMaxAbs,
        bool keepBranchFlows,
        double massBalanceRelativeTolerance) const {
    ventilation::PressureSolutionEvaluation eval;
    FlowComputationResult flowComp = calculateFlowRates(pressures, keepBranchFlows);
    if (!flowComp.ok) {
        eval.flowOk = false;
        eval.accepted = false;
        eval.detail = flowComp.detail;
        return eval;
    }
    eval.flowOk = true;
    eval.flows = std::move(flowComp.flows);
    eval.branchFlows = std::move(flowComp.branchFlows);
    // mass: Σṁ/ρ0 [m³/s 相当] で判定する。相対許容の Σ|Q| は体積流量のまま。
    eval.allNodeBalances = verifyBalance(
        ventilation::flow_curve::massBalance() ? flowComp.balanceFlows : eval.flows);
    eval.solvedNodeMetrics = ventilation::computePressureUnknownBalanceMetrics(
        eval.allNodeBalances,
        network_.getGraph(),
        &eval.flows,
        massBalanceRelativeTolerance);
    eval.accepted = ventilation::acceptMassBalance(
        eval.solvedNodeMetrics, massBalanceMaxAbs, massBalanceRelativeTolerance);
    return eval;
}

ventilation::InterfaceFlowConsistency PressureFlowEval::evaluateInterfaceFlowConsistency(
        const VertexPressures& pressures,
        const std::vector<std::pair<Edge, double>>& frozenFlows) const {
    ventilation::InterfaceFlowConsistency out;
    out.ok = true;
    out.finite = true;
    for (const auto& item : frozenFlows) {
        const Edge e = item.first;
        const double qFixed = item.second;
        auto qOpt = calculateFlowForEdge(pressures, e);
        if (!qOpt || !std::isfinite(*qOpt) || !std::isfinite(qFixed)) {
            out.ok = false;
            out.finite = false;
            return out;
        }
        out.maxAbs = std::max(out.maxAbs, std::abs(*qOpt - qFixed));
        ++out.edgeCount;
    }
    return out;
}

std::optional<std::map<std::string, double>> PressureFlowEval::calculateIndividualFlowRates(
    const VertexPressures& pressures) const {
    std::map<std::string, double> individualFlowRates;

    const auto& graph = network_.getGraph();
    auto edge_range = boost::edges(graph);

    for (auto edge : boost::make_iterator_range(edge_range)) {
        const auto& edgeData = graph[edge];
        auto flowOpt = calculateFlowForEdge(pressures, edge);
        if (!flowOpt) {
            auto sourceVertex = boost::source(edge, graph);
            auto targetVertex = boost::target(edge, graph);
            writeDomainLog(logFile_, "圧力", "[ERROR] 個別風量評価失敗 - " + edgeData.unique_id +
                     " (" + graph[sourceVertex].key + " → " + graph[targetVertex].key + ")");
            return std::nullopt;
        }
        individualFlowRates[edgeData.unique_id] = *flowOpt;
    }

    return individualFlowRates;
}
