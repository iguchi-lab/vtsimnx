#include "core/thermal/thermal_direct_internal.h"
#include "aircon/aircon_airflow.h"
#include "core/thermal/thermal_edge_physics.h"
#include "core/thermal/thermal_moist_air.h"

namespace ThermalSolverLinearDirect::detail {
namespace {

// edge の熱流 heatRate [W]（accumulatePostprocess / evaluatePostprocess の値）から、
// edge が vertex へ与える流入 [W] を返す
double edgeHeatIntoVertex(const Graph& graph, Edge e, Vertex v, double heatRate) {
    const auto& ep = graph[e];
    const Vertex sv = boost::source(e, graph);
    const Vertex tv = boost::target(e, graph);
    if (ep.getTypeCode() == EdgeProperties::TypeCode::Advection) {
        if (ep.flow_rate > 0.0) {
            return (tv == v) ? heatRate : 0.0;
        }
        if (ep.flow_rate < 0.0) {
            return (sv == v) ? heatRate : 0.0;
        }
        return 0.0;
    }
    // conductance / capacity など: sv -= Q, tv += Q（Q=heatRate）
    if (tv == v) return heatRate;
    if (sv == v) return -heatRate;
    return 0.0;
}

bool edgeTouchesVertex(const Graph& graph, Edge e, Vertex v) {
    return boost::source(e, graph) == v || boost::target(e, graph) == v;
}

// 還気→吹出の符号付き顕熱 [W]
double coilSignedSensibleHeatW(const Graph& graph,
                                const ThermalNetwork& network,
                                Vertex acV,
                                bool moistEnthalpy) {
    const auto& ac = graph[acV];
    if (ac.in_node.empty()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const auto& keyToVertex = network.getKeyToVertex();
    auto it = keyToVertex.find(ac.in_node);
    if (it == keyToVertex.end()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const Vertex inV = it->second;

    // Match the equipment mass flow in moist mode. The dry Newton fan
    // equation uses reference density and the uncorrected fan volume.
    const auto processFlow = [&](Vertex from, Vertex to) {
        double flow = 0.0;
        for (auto e : boost::make_iterator_range(boost::out_edges(from, graph))) {
            const auto& ep = graph[e];
            if (ep.getTypeCode() == EdgeProperties::TypeCode::Advection &&
                boost::target(e, graph) == to) {
                flow += thermal_moist_air::coilDutyFlow(ep.flow_rate,ep.advection_density_ratio,moistEnthalpy);
            }
        }
        return std::abs(flow);
    };
    const double flowAbs = std::max(processFlow(inV, acV), processFlow(acV, inV));
    return thermal_moist_air::signedSensibleHeatW(
        graph[inV].current_t,
        graph[inV].current_x,
        graph[acV].current_t,
        graph[acV].current_x,
        flowAbs,
        moistEnthalpy);
}


void accumulateEdgeBalances(Graph& graph, const TopologyCache& topo, size_t curV,
                            bool storeBreakdown, const ConstantRowPlan* balancePlan,
                            std::vector<double>& heatBalance) {
    if (storeBreakdown) {
        for (auto e : boost::make_iterator_range(boost::edges(graph))) {
            thermal_edge_physics::accumulatePostprocess(graph, e, heatBalance, &topo.moist);
        }
    } else if (balancePlan) {
        // 下の全枝の加算と同じ順序・同じ式。熱伝導枝だけグラフを読まずに済ませる。
        const Graph& constGraph = graph;
        std::vector<double> temperature(curV);
        for (size_t i = 0; i < curV; ++i) temperature[i] = graph[i].current_t;
        for (const auto& item : balancePlan->balanceEdges) {
            if (item.plainConduction) {
                const double q = item.conductance * (temperature[item.source] - temperature[item.target]);
                heatBalance[item.source] += -q;
                heatBalance[item.target] += q;
            } else {
                thermal_edge_physics::accumulateBalanceOnly(constGraph, item.edge, heatBalance, &topo.moist);
            }
        }
    } else {
        const Graph& constGraph = graph;
        for (auto e : boost::make_iterator_range(boost::edges(constGraph))) {
            thermal_edge_physics::accumulateBalanceOnly(constGraph, e, heatBalance, &topo.moist);
        }
    }

}

void addNodeSources(Graph& graph, const TopologyCache& topo, size_t curV,
                    std::vector<double>& heatBalance) {
    // 1パス目: heat_source 加算と required_heat_w の初期化
    for (size_t i = 0; i < curV; ++i) {
        heatBalance[i] += graph[i].heat_source;
        if (!topo.vapourOnly.empty()) {
            const auto& term = topo.vapourOnly[i];
            heatBalance[i] += term.previousW - term.slope * graph[i].current_t;
        }
        if (graph[i].getTypeCode() == VertexProperties::TypeCode::Aircon) {
            graph[i].required_heat_w = std::numeric_limits<double>::quiet_NaN();
        }
    }

}

double requiredSensibleLoad(const Graph& graph, const ThermalNetwork& network,
                            const TopologyCache& topo, Vertex acV, Vertex setV,
                            double setBalance, bool storeBreakdown) {
    if (topo.moist.enabled && aircon::airflow::isDuctCentralModel(graph[acV]))
        return coilSignedSensibleHeatW(graph, network, acV, topo.moist.enabled);
    double qAcIntoSet = 0.0;
    bool hasDirectAcSetEdge = false;
    for (auto e : topo.incidentEdges[static_cast<size_t>(setV)]) {
        if (!edgeTouchesVertex(graph, e, acV)) continue;
        hasDirectAcSetEdge = true;
        const double heatRate = storeBreakdown
            ? graph[e].heat_rate
            : thermal_edge_physics::evaluatePostprocess(graph, e, &topo.moist).heatRate;
        qAcIntoSet += edgeHeatIntoVertex(graph, e, setV, heatRate);
    }

    if (hasDirectAcSetEdge) {
        const double qOther = setBalance - qAcIntoSet;
        // qOther>0 = AC以外が室を加熱 → 設定維持には除熱が必要 → Qrequired<0
        return -qOther;
    }
    return coilSignedSensibleHeatW(graph, network, acV, topo.moist.enabled);
}

void updateAirconLoads(const ThermalNetwork& network, Graph& graph,
                       const TopologyCache& topo, bool storeBreakdown,
                       std::vector<double>& heatBalance) {
    // 2パス目: 設定温度維持に必要な符号付き負荷
    // - 還気/吹出が set_node に直結: set 熱収支から AC 寄与を除いた符号反転（正本）
    // - set と AC が非直結（例: set=LDK, in/out=階間）: dual-row 後の set 収支は ≈0 になり
    //   常に Qreq≈0 となるため、コイル処理熱量で代替する
    for (Vertex acV : topo.airconVertices) {
        const size_t i = static_cast<size_t>(acV);
        if (!graph[i].on) continue;

        Vertex setV = topo.airconSetVertex[i];
        if (setV == std::numeric_limits<Vertex>::max()) continue;

        const size_t setIdx = static_cast<size_t>(setV);
        // Moist variable-flow ducts require the coil sensible duty, not
        // the room residual with vapour transport. Other units use the
        // direct setpoint heat contribution when the branch exists.
        graph[i].required_heat_w = requiredSensibleLoad(
            graph, network, topo, acV, setV, heatBalance[setIdx], storeBreakdown);

        // RMSE 用: 固定温度行の残差は空調側へ移す（必要負荷とは別）
        heatBalance[i] = heatBalance[setIdx];
        heatBalance[setIdx] = 0.0;
    }

}

} // namespace

void postprocessAndReport(ThermalNetwork& network,
                          Graph& graph,
                          const TopologyCache& topo,
                          size_t curV,
                          size_t n,
                          const SimulationConstants& constants,
                          const std::string& method,
                          std::ostream& logFile,
                          std::chrono::high_resolution_clock::time_point startTime,
                          DirectTStats& stats,
                          AcceptanceDefect* acceptance,
                          bool storeBreakdown,
                          const ConstantRowPlan* balancePlan) {
    // 採用状態の検査では必ず内訳（出力する heat_rate）を確定する。
    // 反復中は受理判定・空調制御に使う熱収支と required_heat_w だけを求める。
    if (acceptance) storeBreakdown = true;
    std::vector<double> heatBalance(curV, 0.0);
    accumulateEdgeBalances(graph, topo, curV, storeBreakdown, balancePlan, heatBalance);
    addNodeSources(graph, topo, curV, heatBalance);
    updateAirconLoads(network, graph, topo, storeBreakdown, heatBalance);

    double maxB = 0.0, rmseB = 0.0;
    for (auto v : topo.parameterIndexToVertex) {
        double b = heatBalance[static_cast<size_t>(v)];
        maxB = std::max(maxB, std::abs(b));
        rmseB += b * b;
    }
    rmseB = std::sqrt(rmseB / n);
    auto durUs = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::high_resolution_clock::now() - startTime);
    const double durMs = static_cast<double>(durUs.count()) / 1000.0;

    if (acceptance) {
        // 採用状態: 熱収支を対角係数で割った温度欠損 [K] を連成の温度許容で判定する。
        acceptance->defectK = maxNormalizedTemperatureDefectK(graph, topo, heatBalance, acceptance->constantRows);
        const bool ok = std::isfinite(maxB) && std::isfinite(acceptance->defectK) &&
            acceptance->defectK <= acceptance->toleranceK;
        std::ostringstream oss;
        oss << "熱計算(採用状態): " << (ok ? "合格" : "不合格")
            << " (defect_K=" << std::scientific << std::setprecision(6) << acceptance->defectK
            << ", tolerance_K=" << acceptance->toleranceK
            << ", RMSE=" << rmseB << ", maxBalance=" << maxB << ")";
        writeDomainLog(logFile, "熱", oss.str());
        network.setLastThermalConvergence(ok, rmseB, maxB, method);
        return;
    }

    const double balanceTolW = effectiveThermalBalanceToleranceW(constants);
    std::ostringstream oss;
    oss << "熱計算(線形): "
        << (rmseB <= balanceTolW ? "収束" : "未収束")
        << " (method=" << method
        << ", RMSE=" << std::scientific << std::setprecision(6) << rmseB
        << ", maxBalance=" << maxB
        << ", time=" << std::fixed << std::setprecision(3) << durMs << "ms)";
    writeDomainLog(logFile, "熱", oss.str());
    network.setLastThermalConvergence(rmseB <= balanceTolW, rmseB, maxB, method);

    constexpr std::uint64_t kStatsLogInterval = 500;
    // VTSIMNX_TIMINGS 有効時は毎呼び出しで cache stats を出し、性能ベンチで
    // luFactorize / topoRebuild を短ケースでも拾えるようにする。
    const bool timingsEnv = (std::getenv("VTSIMNX_TIMINGS") != nullptr);
    const std::uint64_t statsInterval = timingsEnv ? 1 : kStatsLogInterval;
    if (stats.calls > 0 && (stats.calls % statsInterval) == 0) {
        std::ostringstream ss;
        ss << "DirectT cache stats: calls=" << stats.calls
           << ", n=" << n
           << ", coeffSigChanged=" << stats.coeffSigChanged
           << ", coeffSigFlowChanged=" << stats.coeffSigFlowChanged
           << ", coeffSigAirconOnChanged=" << stats.coeffSigAirconOnChanged
           << ", coeffSigSetNodeChanged=" << stats.coeffSigSetNodeChanged
           << ", missNotAnalyzed=" << stats.reuseMissNotAnalyzed
           << ", missNoFactorized=" << stats.reuseMissNoFactorized
           << ", missSizeMismatch=" << stats.reuseMissSizeMismatch
           << ", missCoeffSigMismatch=" << stats.reuseMissCoeffSigMismatch
           << ", topoRebuild=" << stats.topoRebuild
           << ", rhsPrecomputeRebuild=" << stats.rhsPrecomputeRebuild
           << ", rhsOnlyBuild=" << stats.rhsOnlyBuild
           << ", fullBuild=" << stats.fullBuild
           << ", patternRebuild=" << stats.patternRebuild
           << ", solveCached=" << stats.solveCached
           << ", solveFull=" << stats.solveFull
           << ", rhsSolutionReuse=" << stats.rhsSolutionReuse
           << ", postprocessReuse=" << stats.postprocessReuse
           << ", cholFactorize=" << stats.cholFactorize
           << ", luFactorize=" << stats.luFactorize;
        writeDomainLog(logFile, "熱", ss.str());
    }
}

double maxNormalizedTemperatureDefectK(const Graph& graph,
                                       const TopologyCache& topo,
                                       const std::vector<double>& balance,
                                       const ConstantRowPlan* constantRows) {
    // 熱収支の行の対角（その節点温度の係数の絶対値 [W/K]）。組立と同じ係数を使う。
    auto diagonalAt = [&](Vertex balanceV) {
        double diag = topo.vapourOnly.empty() ? 0. : -topo.vapourOnly[balanceV].slope;
        for (auto edge : topo.incidentEdges[static_cast<size_t>(balanceV)]) {
            if (!thermal_edge_physics::isActive(graph[edge])) continue;
            thermal_edge_physics::assembleTemperatureCoeffsAtNode(
                graph, edge, balanceV, 1.0,
                [&](Vertex col, double coeff) { if (col == balanceV) diag += coeff; },
                &topo.moist);
        }
        return std::abs(diag);
    };
    double maxDefect = 0.0;
    for (size_t row = 0; row < topo.parameterIndexToVertex.size(); ++row) {
        const Vertex v = topo.parameterIndexToVertex[row];
        const size_t i = static_cast<size_t>(v);
        if (i >= balance.size()) continue;
        // 運転中の空調の行は設定室の熱収支（postprocessAndReport が移した値）
        Vertex balanceV = v;
        if (graph[v].getTypeCode() == VertexProperties::TypeCode::Aircon && graph[v].on) {
            const Vertex setV = topo.airconSetVertex[i];
            if (setV != std::numeric_limits<Vertex>::max()) balanceV = setV;
        }
        // 係数が一定の行（空調の行は含まれない）は、組立時に控えた対角を使う。
        const double diagonal = constantRows && constantRows->isConstant[row]
            ? std::abs(constantRows->diagonal[row]) : diagonalAt(balanceV);
        const double defect = std::abs(balance[i]) / std::max(diagonal, 1e-30);
        if (!std::isfinite(defect)) return std::numeric_limits<double>::infinity();
        maxDefect = std::max(maxDefect, defect);
    }
    return maxDefect;
}

} // namespace ThermalSolverLinearDirect::detail
