#pragma once

#include "types/graph_types.h"

#include <boost/range/iterator_range.hpp>
#include <vector>

namespace simulation::detail {

// A trial can touch these fields even on a node without an equipment model.
// Keep the same restore set on both graphs, independent of node type.
struct AirconRetryState {
    AirconTimestepNodeState aircon_step;
    double current_pre_temp, required_heat_w, aircon_moisture_removal_kg_s;
    AirconRequestedMode current_mode;
    AirconControlState aircon_control_state;
    bool on;
};

struct NodeRetryState {
    double current_p, current_t, current_x, current_w, heat_source;
    AirconRetryState equipment;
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

inline void copyRuntime(const VertexProperties& from, NodeRetryState& to) {
    copyNodeValues(from, to);
    copyAirconTimestepNodeState(from, to.equipment);
}

inline void copyRuntime(const NodeRetryState& from, VertexProperties& to) {
    copyNodeValues(from, to);
    copyAirconTimestepNodeState(from.equipment, to);
}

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
    std::vector<NodeRetryState> thermalNodes, ventilationNodes;
    std::vector<EdgeRetryState> ventilationEdges;

    void capture(const Graph& thermal, const Graph& ventilation) {
        const auto captureNodes = [](const Graph& graph, std::vector<NodeRetryState>& nodes) {
            nodes.resize(boost::num_vertices(graph));
            for (auto v : boost::make_iterator_range(boost::vertices(graph)))
                copyRuntime(graph[v], nodes[v]);
        };
        captureNodes(thermal, thermalNodes);
        captureNodes(ventilation, ventilationNodes);
        ventilationEdges.resize(boost::num_edges(ventilation));
        std::size_t index = 0;
        for (auto e : boost::make_iterator_range(boost::edges(ventilation)))
            copyEdgeValues(ventilation[e], ventilationEdges[index++]);
    }

    void restore(Graph& thermal, Graph& ventilation) const {
        const auto restoreNodes = [](Graph& graph, const std::vector<NodeRetryState>& nodes) {
            for (auto v : boost::make_iterator_range(boost::vertices(graph)))
                copyRuntime(nodes[v], graph[v]);
        };
        restoreNodes(thermal, thermalNodes);
        restoreNodes(ventilation, ventilationNodes);
        std::size_t index = 0;
        for (auto e : boost::make_iterator_range(boost::edges(ventilation)))
            copyEdgeValues(ventilationEdges[index++], ventilation[e]);
    }
};

} // namespace simulation::detail
