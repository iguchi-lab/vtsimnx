#pragma once

#include "types/graph_types.h"
#include <utility>
#include <vector>

namespace simulation::detail {

// Control-only aircons also carry trial state, even without an equipment
// model. Include both thermal and ventilation copies of each aircon.
struct AirconRetryState {
    AirconTimestepNodeState aircon_step;
    double current_pre_temp, required_heat_w, aircon_moisture_removal_kg_s;
    AirconRequestedMode current_mode;
    AirconControlState aircon_control_state;
    bool on;
};

struct NodeRetryState {
    double current_p, current_t, current_x, current_w, heat_source;
};

struct EdgeRetryState {
    double flow_rate, advection_density_ratio, current_vol;
    double p_max, p1, q_max, q1;
    double p_max_rated, p1_rated, q_max_rated, q1_rated;
    bool fan_curve_rated;
};

static_assert(sizeof(NodeRetryState) < sizeof(VertexProperties));
static_assert(sizeof(EdgeRetryState) < sizeof(EdgeProperties));

// Use the same field lists in both directions.
template<class Source, class Destination>
inline void copyNodeValues(const Source& from, Destination& to) {
    to.current_p = from.current_p;
    to.current_t = from.current_t;
    to.current_x = from.current_x;
    to.current_w = from.current_w;
    to.heat_source = from.heat_source;
}

// Physical fields belong to every node. Equipment fields are written
// only at aircon vertices. Rebuild their index on each capture so that
// a new graph with the same size cannot reuse an earlier vertex mapping.
struct NodeSnapshot {
    std::vector<NodeRetryState> values;
    std::vector<std::pair<Vertex, AirconRetryState>> equipment;

    void capture(const Graph& graph) {
        values.resize(graph.vertexCount());
        equipment.clear();
        for (auto v : graph.vertices()) {
            copyNodeValues(graph[v], values[v]);
            if (graph[v].getTypeCode() == VertexProperties::TypeCode::Aircon)
                copyAirconTimestepNodeState(graph[v], equipment.emplace_back(v, AirconRetryState{}).second);
        }
    }

    void restore(Graph& graph) const {
        for (auto v : graph.vertices()) copyNodeValues(values[v], graph[v]);
        for (const auto& [v, state] : equipment) copyAirconTimestepNodeState(state, graph[v]);
    }
};

template<class Source, class Destination>
inline void copyEdgeValues(const Source& from, Destination& to) {
    to.flow_rate = from.flow_rate;
    to.advection_density_ratio = from.advection_density_ratio;
    to.current_vol = from.current_vol;
    to.p_max = from.p_max;
    to.p1 = from.p1;
    to.q_max = from.q_max;
    to.q1 = from.q1;
    to.fan_curve_rated = from.fan_curve_rated;
    to.p_max_rated = from.p_max_rated;
    to.p1_rated = from.p1_rated;
    to.q_max_rated = from.q_max_rated;
    to.q1_rated = from.q1_rated;
}

// Trial solves preserve topology, so vertex descriptors and edge order remain
// valid. Restore properties in place to keep descriptor-based caches valid.
struct CoupledNetworkRuntimeState {
    NodeSnapshot thermalNodes, ventilationNodes;
    std::vector<EdgeRetryState> ventilationEdges;

    void capture(const Graph& thermal, const Graph& ventilation) {
        thermalNodes.capture(thermal);
        ventilationNodes.capture(ventilation);
        ventilationEdges.resize(ventilation.edgeCount());
        std::size_t index = 0;
        for (auto e : ventilation.edges())
            copyEdgeValues(ventilation[e], ventilationEdges[index++]);
    }

    void restore(Graph& thermal, Graph& ventilation) const {
        thermalNodes.restore(thermal);
        ventilationNodes.restore(ventilation);
        std::size_t index = 0;
        for (auto e : ventilation.edges())
            copyEdgeValues(ventilationEdges[index++], ventilation[e]);
    }
};

} // namespace simulation::detail
