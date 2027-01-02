#pragma once

#include "network/node_state_view.h"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace output_order {

// Only the pressure and temperature networks exclude isolated vertices.
inline std::vector<std::uint8_t> connectedVertices(const Graph& graph) {
    std::vector<std::uint8_t> connected(graph.vertexCount(), 0);
    for (auto e : graph.edges()) {
        connected[graph.source(e)] = 1;
        connected[graph.target(e)] = 1;
    }
    return connected;
}

inline std::string branchKey(std::string key) {
    const std::string suffix = "_000";
    if (key.size() > suffix.size() && key.rfind(suffix) == key.size() - suffix.size())
        key.erase(key.size() - suffix.size());
    return key;
}

// Keys and descriptors must have identical order. Only normalized branch
// names need a second collision check, within their own output series.
template<class Index>
void orderColumns(std::vector<std::pair<std::string, Index>>& items,
                  std::vector<Index>& indices, std::vector<std::string>& keys,
                  const std::string& collision = "") {
    std::sort(items.begin(), items.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    indices.clear();
    keys.clear();
    indices.reserve(items.size());
    keys.reserve(items.size());
    for (auto& [key, index] : items) {
        if (!collision.empty() && !keys.empty() && !key.empty() && key == keys.back())
            throw std::runtime_error(collision + ": \"" + key + "\"");
        keys.push_back(std::move(key));
        indices.push_back(index);
    }
}

template<class Include>
void selectNodes(const Graph& graph, Include include,
                 std::vector<Vertex>& vertices, std::vector<std::string>& keys) {
    std::vector<std::pair<std::string, Vertex>> items;
    items.reserve(graph.vertexCount() / 4 + 1);
    for (auto v : graph.vertices()) {
        const auto& node = graph[v];
        if (include(node)) items.emplace_back(node.key, v);
    }
    orderColumns(items, vertices, keys);
}

// Keep only the column order. Values and lookup maps belong to the graph owner.
struct NodeColumns {
    NodeTopology topology;
    std::vector<Vertex> vertices;
    std::vector<std::string> keys;

    template<class Include>
    const auto& select(ConstNodeStateView state, Include include) {
        if (!topology.matches(state)) {
            selectNodes(state.graph, include, vertices, keys);
            topology.capture(state);
        }
        return keys;
    }
};

template<class Index, class Properties>
std::vector<double> values(const Graph& graph, const std::vector<Index>& indices,
                           double Properties::*field) {
    std::vector<double> result(indices.size());
    for (std::size_t i = 0; i < indices.size(); ++i)
        result[i] = graph[indices[i]].*field;
    return result;
}

} // namespace output_order
