#include "core/thermal/thermal_direct_internal.h"
#include "core/thermal/thermal_edge_physics.h"

namespace ThermalSolverLinearDirect::detail {

// Both reduced PTX and the condensation correction differentiate the
// same vapour inventory. Keep dedicated and lumped storage exclusive.
void addVapourStorageRates(const Graph& graph, const TopologyCache& topo, std::vector<double>& rates) {
    for (Vertex v : topo.vapourOnlyVertices)
        rates[v] += graph[v].effectiveMoistureCapacity() / topo.moist.dt;
    for (const auto& [air, edge] : topo.airCapacityEdges)
        if (graph[edge].current_enabled)
            rates[air] += thermal_edge_physics::airRhoVOverDt(graph, edge, topo.moist);
}

namespace {

// Include both possible balance rows so a mode change needs no pattern rebuild.
void buildRowPattern(const Graph& graph, TopologyCache& topo) {
    const size_t n = topo.parameterIndexToVertex.size();
    topo.rowColsPattern.resize(n);
    topo.rowIndexMaps.resize(n);
    for (size_t r = 0; r < n; ++r) {
        auto& cols = topo.rowColsPattern[r];
        cols.push_back(static_cast<int>(r));
        const auto addIncident = [&](Vertex v) {
            for (Edge e : topo.incidentEdges[v]) {
                for (Vertex end : {graph.source(e), graph.target(e)}) {
                    const int col = topo.vertexToParameterIndex[end];
                    if (col >= 0) cols.push_back(col);
                }
            }
        };
        const Vertex v = topo.parameterIndexToVertex[r];
        addIncident(v);
        const Vertex room = topo.airconSetVertex[v];
        if (room != std::numeric_limits<Vertex>::max()) addIncident(room);
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        topo.rowIndexMaps[r].buildFromCols(cols);
    }
}

void indexCoefficientChanges(const Graph& graph, TopologyCache& topo) {
    for (Vertex ac : topo.airconVertices) {
        const Vertex room = topo.airconSetVertex[ac];
        const auto& edges = topo.incidentEdges[ac];
        if (graph[ac].calc_t || (room != std::numeric_limits<Vertex>::max() && graph[room].calc_t) ||
            std::any_of(edges.begin(), edges.end(), [&](Edge e) {
                return graph[e].getTypeCode() == EdgeProperties::TypeCode::Advection;
            }))
            topo.coeffRelevantAirconVertices.push_back(ac);
    }
    for (Vertex room : topo.parameterIndexToVertex)
        if (!topo.airconBySetVertex[room].empty()) topo.coeffRelevantSetVertices.push_back(room);

    // 係数署名の固定部分（#234）。順序は computeCoeffSignatureBreakdown と同じく
    // 始点の頂点順・接続枝の登録順。
    for (size_t vi = 0; vi < topo.incidentEdges.size(); ++vi) {
        for (auto e : topo.incidentEdges[vi]) {
            if (graph.source(e) != static_cast<Vertex>(vi)) continue;
            const auto& ep = graph[e];
            if (ep.getTypeCode() == EdgeProperties::TypeCode::Advection) continue;
            topo.enableSigEdges.push_back(e);
            topo.enableSigStatic = thermal_linear_utils::fnv1a64_update(
                topo.enableSigStatic,
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(vi)) << 32) ^
                    static_cast<std::uint64_t>(static_cast<std::uint32_t>(graph.target(e))));
            topo.enableSigStatic = thermal_linear_utils::fnv1a64_update(
                topo.enableSigStatic, static_cast<std::uint64_t>(ep.getTypeCode()));
        }
    }
}

} // namespace

void rebuildTopologyCache(const ThermalNetwork& network,
                          const Graph& graph,
                          size_t curV,
                          size_t curE,
                          TopologyCache& topo) {
    topo = TopologyCache{};
    topo.graphPtr = &graph;
    topo.numVertices = curV;
    topo.numEdges = curE;
    topo.topologyRevision = network.getTopologyRevision();

    std::vector<bool> hasStorage(curV);
    topo.incidentEdges.resize(curV);
    for (Edge e : graph.edges()) {
        topo.incidentEdges[graph.source(e)].push_back(e);
        topo.incidentEdges[graph.target(e)].push_back(e);
        if (graph[e].getTypeCode() == EdgeProperties::TypeCode::Advection)
            topo.advectionEdges.push_back(e);
        if (!thermal_edge_physics::isAirCapacityEdge(graph, e)) continue;
        const Vertex air = thermal_edge_physics::airVertexOfCapacityEdge(graph, e);
        hasStorage[air] = true;
        topo.airCapacityEdges.emplace_back(air, e);
        if (thermal_edge_physics::isDedicatedAirCapacityEdge(graph[e]))
            topo.dedicatedAirEdges.emplace_back(air, e);
    }

    topo.airconBySetVertex.resize(curV);
    topo.airconSetVertex.assign(curV, std::numeric_limits<Vertex>::max());
    topo.vertexToParameterIndex.assign(curV, -1);
    const auto& keys = network.getKeyToVertex();
    for (Vertex v : graph.vertices()) {
        const auto& node = graph[v];
        if (node.calc_t) {
            topo.vertexToParameterIndex[v] = static_cast<int>(topo.nodeNames.size());
            topo.nodeNames.push_back(node.key);
            topo.parameterIndexToVertex.push_back(v);
            if (node.calc_x && !(node.v <= 0.) && !hasStorage[v])
                topo.vapourOnlyVertices.push_back(v);
        }
        if (node.getTypeCode() != VertexProperties::TypeCode::Aircon) continue;
        topo.airconVertices.push_back(v);
        if (node.set_node.empty()) continue;
        const auto it = keys.find(node.set_node);
        if (it == keys.end()) continue;
        topo.airconBySetVertex[it->second].push_back(v);
        topo.airconSetVertex[v] = it->second;
    }
    buildRowPattern(graph, topo);
    indexCoefficientChanges(graph, topo);
    topo.initialized = true;
}

} // namespace ThermalSolverLinearDirect::detail


