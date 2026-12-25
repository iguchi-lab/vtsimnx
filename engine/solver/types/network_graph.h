#pragma once

#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

using Vertex = std::size_t;

// Distinct from Vertex so graph[v] and graph[e] remain type-safe.
struct Edge {
    std::size_t id = std::numeric_limits<std::size_t>::max();
    friend bool operator==(Edge a, Edge b) { return a.id == b.id; }
    friend bool operator!=(Edge a, Edge b) { return !(a == b); }
};

// The solver builds directed networks once, then changes properties, not topology.
// IDs survive insertion and graph copies; references/iterators are used only while
// the topology is unchanged. Rebuilding a network invalidates its cached IDs.
template<class NodeProperties, class BranchProperties>
class NetworkGraph {
    struct Link {
        Vertex from, to;
        BranchProperties properties;
    };
    std::vector<NodeProperties> nodes_;
    std::vector<Vertex> vertices_;
    std::vector<Link> links_;
    std::vector<std::vector<Edge>> outgoing_;
    mutable std::vector<Edge> orderedEdges_;

public:
    explicit NetworkGraph(std::size_t n = 0)
        : nodes_(n), vertices_(n), outgoing_(n) {
        std::iota(vertices_.begin(), vertices_.end(), Vertex{0});
    }

    Vertex addVertex(const NodeProperties& properties = {}) {
        const Vertex v = nodes_.size();
        nodes_.push_back(properties);
        vertices_.push_back(v);
        outgoing_.emplace_back();
        return v;
    }

    Edge addEdge(Vertex from, Vertex to, const BranchProperties& properties = {}) {
        if (from >= nodes_.size() || to >= nodes_.size())
            throw std::out_of_range("network edge endpoint");
        const Edge e{links_.size()};
        links_.push_back({from, to, properties});
        outgoing_[from].push_back(e);
        return e;
    }

    std::size_t vertexCount() const { return nodes_.size(); }
    std::size_t edgeCount() const { return links_.size(); }
    const std::vector<Vertex>& vertices() const { return vertices_; }
    const std::vector<Edge>& outEdges(Vertex v) const { return outgoing_[v]; }
    const std::vector<Edge>& edges() const {
        // Preserve adjacency_list<vecS, vecS, directedS> traversal:
        // ascending source ID, insertion order within each source.
        if (orderedEdges_.size() != links_.size()) {
            orderedEdges_.clear();
            orderedEdges_.reserve(links_.size());
            for (const auto& out : outgoing_)
                orderedEdges_.insert(orderedEdges_.end(), out.begin(), out.end());
        }
        return orderedEdges_;
    }

    Vertex source(Edge e) const { return links_[e.id].from; }
    Vertex target(Edge e) const { return links_[e.id].to; }
    std::optional<Edge> findEdge(Vertex from, Vertex to) const {
        for (Edge e : outEdges(from))
            if (target(e) == to) return e;
        return std::nullopt;
    }

    NodeProperties& operator[](Vertex v) { return nodes_[v]; }
    const NodeProperties& operator[](Vertex v) const { return nodes_[v]; }
    BranchProperties& operator[](Edge e) { return links_[e.id].properties; }
    const BranchProperties& operator[](Edge e) const { return links_[e.id].properties; }
};
