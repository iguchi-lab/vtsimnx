#pragma once

#include "core/ventilation/pressure_balance.h"

#include <iosfwd>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

class VentilationNetwork;

namespace ventilation {
// The full state includes prescribed pressures, in graph order.
inline VertexPressures snapshotPressures(const Graph& graph) {
    VertexPressures out(graph.vertexCount());
    for (auto v : graph.vertices()) {
        out[v] = graph[v].current_p;
    }
    return out;
}

} // namespace ventilation

// 頂点番号で引く圧力からの流量評価と物理合否。流量式・許容値は変えない。
// ノード名は外部出力・ログ・エラー表示にだけ使う。
class PressureFlowEval {
public:
    PressureFlowEval(VentilationNetwork& network, std::ostream& logFile);

    double calculateTotalPressure(double pressure, double temperature, double height, double humidity = 0.0) const;

    // 外部出力用。未知圧はノード名順の配列、固定圧ノードは current_p。
    PressureMap extractPressures(const std::vector<double>& pressures,
                                 const std::vector<std::string>& nodeNames) const;

    // 評価用。vertexToParameterIndex は頂点番号 -> 未知圧の添字（無ければ -1）。
    VertexPressures extractVertexPressures(const std::vector<double>& pressures,
                                           const std::vector<int>& vertexToParameterIndex) const;
    VertexPressures vertexPressuresFromMap(const PressureMap& pressureMap) const;
    // 全頂点を出す。NaN もそのまま残す。
    PressureMap toPressureMap(const VertexPressures& pressures) const;

    std::optional<double> calculateFlowForEdge(const VertexPressures& pressures, Edge edge) const;

    std::optional<std::map<std::string, double>> calculateIndividualFlowRates(
        const VertexPressures& pressures) const;

    ventilation::PressureSolutionEvaluation evaluatePressureSolution(
        const VertexPressures& pressures,
        double massBalanceMaxAbs,
        bool keepBranchFlows = false,
        double massBalanceRelativeTolerance = 0.0) const;

    ventilation::InterfaceFlowConsistency evaluateInterfaceFlowConsistency(
        const VertexPressures& pressures,
        const std::vector<std::pair<Edge, double>>& frozenFlows) const;

private:
    struct FlowComputationResult {
        FlowRateMap flows;
        FlowBalanceMap balances;
        ventilation::BranchFlowRateMap branchFlows;
        bool ok = true;
        std::string detail;
    };

    FlowComputationResult calculateFlowRates(const VertexPressures& pressures, bool keepBranchFlows) const;

    VentilationNetwork& network_;
    std::ostream& logFile_;
};
