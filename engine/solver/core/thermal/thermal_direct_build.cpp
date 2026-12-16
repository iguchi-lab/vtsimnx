#include "core/thermal/thermal_direct_internal.h"
#include "core/thermal/thermal_edge_physics.h"

namespace ThermalSolverLinearDirect::detail {

namespace {

// 係数が枝の enable だけで決まる行か。移流・空調・湿り容量のどれかに触れる行は含めない。
bool rowHasConstantCoefficients(const Graph& graph, const TopologyCache& topo, Vertex v) {
    if (graph[v].getTypeCode() == VertexProperties::TypeCode::Aircon) return false;
    if (!topo.airconBySetVertex[static_cast<size_t>(v)].empty()) return false;
    for (auto edge : topo.incidentEdges[static_cast<size_t>(v)]) {
        if (graph[edge].getTypeCode() == EdgeProperties::TypeCode::Advection) return false;
        if (topo.moist.enabled && thermal_edge_physics::isAirCapacityEdge(graph, edge)) return false;
    }
    return true;
}

// 組立済みの system から、係数が一定の行と、その右辺の項（通常の組立と同じ順序）を控える。
void captureConstantRows(const Graph& graph, const TopologyCache& topo, std::uint64_t enableSig,
                         LinearSystem& system) {
    using RhsTerm = ConstantRowPlan::RhsTerm;
    const size_t n = topo.parameterIndexToVertex.size();
    auto& plan = system.constantRows;
    plan.isConstant.assign(n, 0);
    plan.diagonal.assign(n, 0.0);
    plan.termBegin.assign(n + 1, 0);
    plan.rhsTerms.clear();
    for (size_t i = 0; i < n; ++i) {
        const Vertex v = topo.parameterIndexToVertex[i];
        // 係数がすべて 0 の行は、拘束なしの判定を毎回やり直すので控えない。
        if (!system.unconstrainedRows[i] && rowHasConstantCoefficients(graph, topo, v) &&
            std::any_of(system.A[i].begin(), system.A[i].end(), [](double a) { return a != 0.0; })) {
            plan.isConstant[i] = 1;
            for (auto edge : topo.incidentEdges[static_cast<size_t>(v)]) {
                const auto& ep = graph[edge];
                if (!thermal_edge_physics::isActive(ep)) continue;
                thermal_edge_physics::assembleTemperatureCoeffsAtNode(
                    graph, edge, v, 1.0,
                    [&](Vertex col, double coeff) {
                        if (col == v) plan.diagonal[i] += coeff;
                        if (topo.vertexToParameterIndex[static_cast<size_t>(col)] < 0)
                            plan.rhsTerms.push_back({RhsTerm::Kind::KnownTemperature, coeff, col, edge});
                    },
                    &topo.moist);
                const Vertex sv = boost::source(edge, graph);
                if (ep.getTypeCode() == EdgeProperties::TypeCode::HeatGeneration) {
                    plan.rhsTerms.push_back({RhsTerm::Kind::HeatGeneration,
                                             thermal_edge_physics::heatGenerationRhsSignAtNode(v, sv), v, edge});
                } else if (ep.getTypeCode() == EdgeProperties::TypeCode::ResponseConduction) {
                    plan.rhsTerms.push_back({thermal_edge_physics::responseHistIsSrcSide(v, sv)
                                                 ? RhsTerm::Kind::ResponseSrc : RhsTerm::Kind::ResponseTgt,
                                             1.0, v, edge});
                }
            }
        }
        plan.termBegin[i + 1] = plan.rhsTerms.size();
    }
    plan.balanceEdges.clear();
    plan.balanceEdges.reserve(static_cast<size_t>(boost::num_edges(graph)));
    for (auto edge : boost::make_iterator_range(boost::edges(graph))) {
        const auto& ep = graph[edge];
        const auto tc = ep.getTypeCode();
        const bool advection = tc == EdgeProperties::TypeCode::Advection;
        // 移流枝の有効・無効は enableSig に含まれないので、無効でも控えて毎回判定する。
        if (!advection && !thermal_edge_physics::isActive(ep)) continue;
        ConstantRowPlan::BalanceEdge item;
        item.edge = edge;
        item.source = static_cast<std::uint32_t>(boost::source(edge, graph));
        item.target = static_cast<std::uint32_t>(boost::target(edge, graph));
        item.plainConduction = tc == EdgeProperties::TypeCode::Conductance &&
            !(topo.moist.enabled && thermal_edge_physics::isAirCapacityEdge(graph, edge));
        item.conductance = ep.conductance;
        plan.balanceEdges.push_back(item);
    }
    plan.enableSig = enableSig;
    plan.moistEnabled = topo.moist.enabled;
    plan.valid = true;
}

double constantRowRhs(const Graph& graph, const ConstantRowPlan& plan, size_t row, double b) {
    using Kind = ConstantRowPlan::RhsTerm::Kind;
    for (size_t k = plan.termBegin[row]; k < plan.termBegin[row + 1]; ++k) {
        const auto& term = plan.rhsTerms[k];
        switch (term.kind) {
        case Kind::KnownTemperature:
            b -= term.coeff * graph[term.vertex].current_t;
            break;
        case Kind::HeatGeneration:
            b += term.coeff * graph[term.edge].current_heat_generation;
            break;
        case Kind::ResponseSrc:
            b += thermal_direct_response::evalResponseHistoryWattSrc(graph[term.edge]);
            break;
        case Kind::ResponseTgt:
            b += thermal_direct_response::evalResponseHistoryWattTgt(graph[term.edge]);
            break;
        }
    }
    return b;
}

} // namespace

void buildLinearSystemAbsoluteFast(const Graph& graph, const TopologyCache& topo, std::uint64_t enableSig,
                                   LinearSystem& system) {
    const size_t n = topo.parameterIndexToVertex.size();
    auto& plan = system.constantRows;
    const bool reuseConstantRows = plan.matches(n, enableSig, topo.moist.enabled);
    system.unconstrainedRows.assign(n, false);
    std::fill(system.b.begin(), system.b.end(), 0.0);
    std::vector<size_t> zeroRows;
    auto addCoeffOrKnownToB = [&](size_t row, const TopologyCache::RowIndexMap& rowMap, Vertex colVertex, double aCoeff) {
        int colIdx = topo.vertexToParameterIndex[static_cast<size_t>(colVertex)];
        if (colIdx >= 0) {
            int local = rowMap.get(colIdx);
            if (local >= 0) system.addCoefficientLocal(row, local, aCoeff);
        } else {
            system.b[row] -= aCoeff * graph[colVertex].current_t;
        }
    };

    auto processNodeNet = [&](size_t row, const TopologyCache::RowIndexMap& rowMap, Vertex v, double f) {
        for (auto edge : topo.incidentEdges[static_cast<size_t>(v)]) {
            thermal_edge_physics::assembleEdgeAtNode(
                graph,
                edge,
                v,
                f,
                [&](Vertex col, double aCoeff) { addCoeffOrKnownToB(row, rowMap, col, aCoeff); },
                [&](double delta) { system.b[row] += delta; },
                &topo.moist);
        }
    };

    for (size_t i = 0; i < n; ++i) {
        const Vertex v = topo.parameterIndexToVertex[i];
        if (reuseConstantRows && plan.isConstant[i]) {
            // 設定温度の候補行とゼロ行は一定行に含めない。右辺だけ更新する。
            system.b[i] = constantRowRhs(graph, plan, i,
                system.b[i] + thermal_edge_physics::heatSourceToRhs(graph[v].heat_source));
            continue;
        }

        auto& row = system.A[i];
        std::fill(row.begin(), row.end(), 0.0);
        const auto& units = topo.airconBySetVertex[static_cast<size_t>(v)];
        const auto active = std::find_if(units.begin(), units.end(),
                                         [&](Vertex ac) { return graph[ac].on; });
        if (active != units.end()) {
            system.b[i] = graph[*active].current_pre_temp;
            const int local = topo.rowIndexMaps[i].get(static_cast<int>(i));
            if (local >= 0) row[static_cast<size_t>(local)] = 1.0;
            else zeroRows.push_back(i);
            continue;
        }

        system.b[i] += thermal_edge_physics::heatSourceToRhs(graph[v].heat_source);
        if (graph[v].getTypeCode() == VertexProperties::TypeCode::Aircon && graph[v].on) {
            Vertex setV = topo.airconSetVertex[static_cast<size_t>(v)];
            if (setV != std::numeric_limits<Vertex>::max())
                processNodeNet(i, topo.rowIndexMaps[i], setV, 1.0);
            else
                processNodeNet(i, topo.rowIndexMaps[i], v, 1.0);
        } else {
            processNodeNet(i, topo.rowIndexMaps[i], v, 1.0);
        }
        if (std::none_of(row.begin(), row.end(), [](double a) { return a != 0.0; }))
            zeroRows.push_back(i);
    }
    // A zero-volume plenum disconnected by a stopped fan has no temperature
    // equation. Retaining its last temperature is a gauge, not added heat.
    // Require both a zero row and a zero column; never hide an unbalanced
    // through-flow or an active setpoint constraint.
    if (!zeroRows.empty()) {
        std::vector<bool> nonzeroColumn(n, false);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < system.A[i].size(); ++j)
                if (system.A[i][j] != 0.0) nonzeroColumn[system.colIndices[i][j]] = true;
        for (size_t i : zeroRows) {
            if (nonzeroColumn[i]) continue;
            system.unconstrainedRows[i] = true;
            const int local = topo.rowIndexMaps[i].get(static_cast<int>(i));
            if (local >= 0) system.A[i][static_cast<size_t>(local)] = 1.0;
        }
    }
    if (!reuseConstantRows) captureConstantRows(graph, topo, enableSig, system);
}

} // namespace ThermalSolverLinearDirect::detail
