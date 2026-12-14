#pragma once

#include "types/graph_types.h"

#include <boost/range/iterator_range.hpp>
#include <vector>

namespace simulation::detail {

// Copy the state a coupled trial can change, without copying annual schedules.
inline void copyRuntime(const VertexProperties& from, VertexProperties& to) {
    to.current_p = from.current_p;
    to.current_t = from.current_t;
    to.current_x = from.current_x;
    to.current_w = from.current_w;
    to.heat_source = from.heat_source;
    copyAirconTimestepNodeState(from, to);
}

inline void copyRuntime(const EdgeProperties& from, EdgeProperties& to) {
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
    std::vector<VertexProperties> thermalNodes, ventilationNodes;
    std::vector<EdgeProperties> ventilationEdges;

    void capture(const Graph& thermal, const Graph& ventilation) {
        const auto captureNodes = [](const Graph& graph, std::vector<VertexProperties>& nodes) {
            nodes.resize(boost::num_vertices(graph));
            for (auto v : boost::make_iterator_range(boost::vertices(graph)))
                copyRuntime(graph[v], nodes[v]);
        };
        captureNodes(thermal, thermalNodes);
        captureNodes(ventilation, ventilationNodes);
        ventilationEdges.resize(boost::num_edges(ventilation));
        std::size_t index = 0;
        for (auto e : boost::make_iterator_range(boost::edges(ventilation)))
            copyRuntime(ventilation[e], ventilationEdges[index++]);
    }

    void restore(Graph& thermal, Graph& ventilation) const {
        const auto restoreNodes = [](Graph& graph, const std::vector<VertexProperties>& nodes) {
            for (auto v : boost::make_iterator_range(boost::vertices(graph)))
                copyRuntime(nodes[v], graph[v]);
        };
        restoreNodes(thermal, thermalNodes);
        restoreNodes(ventilation, ventilationNodes);
        std::size_t index = 0;
        for (auto e : boost::make_iterator_range(boost::edges(ventilation)))
            copyRuntime(ventilationEdges[index++], ventilation[e]);
    }
};

} // namespace simulation::detail
