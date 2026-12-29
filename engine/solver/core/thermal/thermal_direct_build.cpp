#include "core/people.h"
#include "core/thermal/thermal_direct_internal.h"
#include "core/thermal/thermal_edge_physics.h"

namespace ThermalSolverLinearDirect::detail {

// Retain inactive edges to clear stale heat rates. Only plain conduction
// can bypass the current flow, source and humidity state during the audit.
void ConstantRowPlan::recordBalanceEdge(const Graph& graph, Edge edge, bool moist) {
    const auto& ep = graph[edge];
    auto& item = balanceEdges.emplace_back();
    item.edge = edge;
    item.source = static_cast<std::uint32_t>(graph.source(edge));
    item.target = static_cast<std::uint32_t>(graph.target(edge));
    item.plainConduction = ep.getTypeCode() == EdgeProperties::TypeCode::Conductance &&
        thermal_edge_physics::isActive(ep) && !(moist && thermal_edge_physics::isAirCapacityEdge(graph, edge));
    item.conductance = ep.conductance;
}

namespace {

// 係数が枝の enable だけで決まる行か。移流・空調・湿り容量のどれかに触れる行は含めない。
bool rowHasConstantCoefficients(const Graph& graph, const TopologyCache& topo, Vertex v) {
    if (graph[v].getTypeCode() == VertexProperties::TypeCode::Aircon) return false;
    if (!topo.airconBySetVertex[static_cast<size_t>(v)].empty()) return false;
    if (topo.moist.enabled && graph[v].calc_x && graph[v].v > 0.) return false;
    for (auto edge : topo.incidentEdges[static_cast<size_t>(v)]) {
        if (graph[edge].getTypeCode() == EdgeProperties::TypeCode::Advection) return false;
        if (topo.moist.enabled && thermal_edge_physics::isAirCapacityEdge(graph, edge)) return false;
    }
    return true;
}

// 組立済みの system から、係数が一定の行と、その右辺の項（通常の組立と同じ順序）を控える。
void captureConstantRows(const Graph& graph, const TopologyCache& topo, std::uint64_t enableSig,
                         LinearSystem& system) {
    const size_t n = topo.parameterIndexToVertex.size();
    auto& plan = system.constantRows;
    plan.isConstant.assign(n, 0);
    plan.diagonal.assign(n, 0.0);
    plan.rhs.reset(n);
    for (size_t i = 0; i < n; ++i) {
        const Vertex v = topo.parameterIndexToVertex[i];
        // 係数がすべて 0 の行は、拘束なしの判定を毎回やり直すので控えない。
        if (!system.unconstrainedRows[i] && rowHasConstantCoefficients(graph, topo, v) &&
            std::any_of(system.A[i].begin(), system.A[i].end(), [](double a) { return a != 0.0; })) {
            plan.isConstant[i] = 1;
            plan.rhs.record(graph, topo, v, &plan.diagonal[i]);
        }
        plan.rhs.begin[i + 1] = plan.rhs.terms.size();
    }
    plan.balanceEdges.clear();
    plan.balanceEdges.reserve(static_cast<size_t>(graph.edgeCount()));
    for (auto edge : graph.edges()) plan.recordBalanceEdge(graph, edge, topo.moist.enabled);
    plan.enableSig = enableSig;
    plan.moistEnabled = topo.moist.enabled;
    plan.valid = true;
}

// A*T = -Q. The controlled room balance moves to the unit row, but
// the source still depends on room temperature. Restore each cached
// coefficient before subtracting its current slope, including zero.
void applyOccupantSlopes(const Graph& graph, const TopologyCache& topo,
                         LinearSystem& system, bool reuseConstantRows) {
    auto& plan = system.constantRows;
    if (!reuseConstantRows) plan.sourceBase.clear();
    size_t slot = 0;
    for (const auto& source : people::sources()) {
        const int column = topo.vertexToParameterIndex[source.room];
        for (auto [receiver, weight] : source.weights) {
            const Vertex ac = activeSetpointAircon(graph, topo, receiver);
            const Vertex balance = ac == std::numeric_limits<Vertex>::max() ? receiver : ac;
            const int row = topo.vertexToParameterIndex[balance];
            if (row < 0) throw std::runtime_error("fixed occupant surface");
            const int index = topo.rowIndexMaps[row].get(column);
            if (index < 0) throw std::runtime_error("missing physical incidence");
            double& coefficient = system.A[row][index];
            if (!reuseConstantRows) plan.sourceBase.push_back(coefficient);
            else if (plan.isConstant[row]) coefficient = plan.sourceBase.at(slot);
            coefficient -= weight * source.slope;
            ++slot;
        }
    }
}

} // namespace

void buildLinearSystemAbsoluteFast(const Graph& graph, const TopologyCache& topo, std::uint64_t enableSig,
                                   LinearSystem& system) {
    const size_t n = topo.parameterIndexToVertex.size();
    auto& plan = system.constantRows;
    const bool reuseConstantRows = plan.matches(n, enableSig, topo.moist.enabled);
    system.unconstrainedRows.assign(n, false);
    // Private neutral-load trials can use a different active set from
    // the last factorization. Read the current graph without mutating topo.
    for (size_t i = 0; i < n; ++i) {
        const Vertex v = topo.parameterIndexToVertex[i];
        if (reuseConstantRows && plan.isConstant[i]) {
            system.b[i] = plan.rhs.evaluate(graph, i, thermal_edge_physics::heatSourceToRhs(graph[v].heat_source));
            continue;
        }
        std::fill(system.A[i].begin(), system.A[i].end(), 0.0);
        const auto& rowMap = topo.rowIndexMaps[i];
        const Vertex ac = activeSetpointAircon(graph, topo, v);
        if (ac != std::numeric_limits<Vertex>::max()) {
            system.b[i] = graph[ac].current_pre_temp;
            system.addCoefficientLocal(i, rowMap.get(static_cast<int>(i)), 1.);
            continue;
        }
        const Vertex balance = balanceVertex(graph, topo, v);
        system.b[i] = thermal_edge_physics::heatSourceToRhs(graph[balance].heat_source);
        const auto add = [&](Vertex col, double coeff) {
            const int j = topo.vertexToParameterIndex[col];
            if (j < 0) system.b[i] -= coeff * graph[col].current_t;
            else system.addCoefficientLocal(i, rowMap.get(j), coeff);
        };
        if (!topo.vapourOnly.empty()) {
            const auto& term = topo.vapourOnly[balance];
            add(balance, -term.slope);
            system.b[i] -= term.previousW;
        }
        for (Edge edge : topo.incidentEdges[balance])
            thermal_edge_physics::assembleEdgeAtNode(graph, edge, balance, 1., add,
                [&](double delta) { system.b[i] += delta; }, &topo.moist);
    }
    applyOccupantSlopes(graph, topo, system, reuseConstantRows);
    // A zero-volume plenum disconnected by a stopped fan has no temperature
    // equation. Retaining its last temperature is a gauge, not added heat.
    // Require both a zero row and a zero column; never hide an unbalanced
    // through-flow or an active setpoint constraint.
    std::vector<size_t> zeroRows;
    for (size_t i = 0; i < n; ++i) {
        if (reuseConstantRows && plan.isConstant[i]) continue;  // 0 でない係数を持つ行だけを控えている
        if (std::none_of(system.A[i].begin(), system.A[i].end(), [](double v) { return v != 0.0; }))
            zeroRows.push_back(i);
    }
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
