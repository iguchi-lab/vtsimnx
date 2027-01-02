#pragma once

#include "types/graph_types.h"
#include "utils/utils.h"
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <sstream>
#include <vector>

namespace network_update {

// Select endpoints once, preserving input order even for parallel branches.
template<class Network, class... Branches>
void addNodes(Network& network, const std::vector<VertexProperties>& nodes,
              std::ostream& logs, int verbosity, const char* name, const Branches&... branches) {
    std::set<std::string> keys;
    const auto collect = [&](const auto& edges) {
        for (const auto& edge : edges) {
            keys.insert(edge.source);
            keys.insert(edge.target);
        }
    };
    (collect(branches), ...);
    for (const auto& node : nodes) {
        if (!keys.count(node.key)) continue;
        network.addNode(node);
        if (verbosity < 2) continue;
        std::ostringstream oss;
        oss << "    " << name << "回路網にノードを追加: " << node.key << " (" << node.type << ") "
            << std::boolalpha << "calc_p:" << node.calc_p << " calc_t:" << node.calc_t
            << " calc_x:" << node.calc_x << " calc_c:" << node.calc_c;
        writeLog(logs, oss.str());
    }
}

inline void addEdge(Graph& graph, const std::unordered_map<std::string, Vertex>& index,
                    const EdgeProperties& edge, const char* name) {
    const auto from = index.find(edge.source), to = index.find(edge.target);
    if (from == index.end() || to == index.end()) {
        std::string missing = from == index.end() ? edge.source : "";
        if (to == index.end()) missing += (missing.empty() ? "" : ", ") + edge.target;
        throw std::runtime_error(std::string(name) + "ブランチ '" + edge.key +
                                 "' に必要なノードが見つかりません: " + missing);
    }
    graph.addEdge(from->second, to->second, edge);
}

struct TimeSeries {
    bool ready = false;
    std::vector<Vertex> vertices;
    std::vector<Edge> edges;

    template<class Include, class AfterUpdate>
    void apply(Graph& graph, int step, Include include, AfterUpdate afterUpdate) {
        if (!ready) {
            vertices.clear();
            edges.clear();
            for (auto v : graph.vertices())
                if (graph[v].needsTimestepUpdate()) vertices.push_back(v);
            for (auto e : graph.edges())
                if (include(graph[e])) edges.push_back(e);
            ready = true;
        }
        for (auto v : vertices) graph[v].updateForTimestep(step);
        for (auto e : edges) {
            graph[e].updateForTimestep(step);
            afterUpdate(graph[e]);
        }
    }
};

} // namespace network_update
