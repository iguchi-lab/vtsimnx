#pragma once

#include "core/ventilation/flow_law.h"
#include <numeric>
#include <unordered_map>
#include <vector>

namespace ventilation {

inline bool couplesPressure(const EdgeProperties& e) {
    using FlowCalculation::FlowLaw;
    const auto law = FlowCalculation::resolveFlowLaw(e);
    return law == FlowLaw::SimpleOpening || law == FlowLaw::Gap || law == FlowLaw::PressureLoss ||
           (law == FlowLaw::Fan && !FlowCalculation::identicallyZeroFlow(e));
}

struct PressureComponent {
    bool hasFixedPressure = false;
    bool hasPressureCoupling = false;
    int anchorParam = -1;
    Vertex anchorVertex{};
};

// Preserve the root and insertion order used to assemble the residual rows.
// Iterative path compression avoids recursion on a long chain of branches.
inline std::unordered_map<int, PressureComponent> pressureComponents(
        const Graph& graph, const std::vector<int>& indices) {
    std::vector<int> parent(graph.vertexCount());
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](int v) {
        while (parent[v] != v) {
            parent[v] = parent[parent[v]];
            v = parent[v];
        }
        return v;
    };
    for (Edge e : graph.edges()) {
        if (!couplesPressure(graph[e])) continue;
        const int source = root(graph.source(e));
        parent[root(graph.target(e))] = source;
    }
    std::unordered_map<int, PressureComponent> components;
    for (Edge e : graph.edges()) {
        if (couplesPressure(graph[e])) components[root(graph.source(e))].hasPressureCoupling = true;
    }
    for (Vertex v : graph.vertices()) {
        auto& info = components[root(v)];
        if (!graph[v].calc_p) info.hasFixedPressure = true;
        else if (info.anchorParam < 0 && v < indices.size() && indices[v] >= 0) {
            info.anchorParam = indices[v];
            info.anchorVertex = v;
        }
    }
    return components;
}

} // namespace ventilation
