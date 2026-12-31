#pragma once

#include "core/ventilation/air_density.h"
#include "core/ventilation/flow_calculation.h"
#include "core/ventilation/pressure_solver.h"

namespace ventilation {

// A pressure-unknown leaf with one passive connection has exactly zero flow.
// Eliminate such branches before the nonlinear solve, then back-substitute
// their hydrostatic pressures. This avoids fitting a near-zero square root
// flow at a stopped fan, without changing the physical acceptance tolerance.
class PassiveDeadEndReduction {
    struct Leaf {
        Vertex vertex;
        Vertex parent;
        Edge edge;
    };
    // A head-free passive component with one fixed pressure has the
    // exact uniform-pressure solution even if its branches form cycles.
    struct FlatComponent {
        Vertex anchor;
        std::vector<Vertex> vertices;
        std::vector<Edge> edges;
    };
    Graph& graph_;
    std::vector<Leaf> leaves_;
    std::vector<FlatComponent> flat_;
    bool restored_ = false;

    // Temporary adjacency is released before the pressure solve. Once a leaf
    // is peeled its edge must also be skipped by the component traversal.
    struct Topology {
        const Graph& graph;
        std::vector<Edge> edges;
        std::vector<std::vector<std::size_t>> incident;
        std::vector<std::size_t> degree;
        std::vector<bool> visited;

        static bool passive(const EdgeProperties& edge) {
            return !FlowCalculation::isFixedVolumeFlowEdge(edge) &&
                   (edge.type == "simple_opening" || edge.type == "gap" || edge.type == "pressure_loss");
        }

        explicit Topology(const Graph& input)
            : graph(input), incident(graph.vertexCount()), degree(incident.size(), 0) {
            for (auto e : graph.edges()) {
                const auto& edge = graph[e];
                if (!edge.current_enabled ||
                    (FlowCalculation::isFixedVolumeFlowEdge(edge) && edge.current_vol == 0.0) ||
                    (!FlowCalculation::isFixedVolumeFlowEdge(edge) && edge.type == "fan" &&
                     edge.q_max == 0.0 && edge.q1 == 0.0)) continue;
                const auto index = edges.size();
                edges.push_back(e);
                for (auto v : {graph.source(e), graph.target(e)}) {
                    incident[v].push_back(index);
                    ++degree[v];
                }
            }
            visited.resize(edges.size(), false);
        }

        void peelLeaves(std::vector<Leaf>& leaves) {
            std::vector<Vertex> pending;
            for (auto v : graph.vertices())
                if (degree[v] == 1) pending.push_back(v);
            for (std::size_t i = 0; i < pending.size(); ++i) {
                const auto v = pending[i];
                if (!graph[v].calc_p || degree[v] != 1) continue;
                for (auto index : incident[v]) {
                    if (visited[index]) continue;
                    const auto e = edges[index];
                    const auto& edge = graph[e];
                    if (!passive(edge)) continue;
                    const auto source = graph.source(e);
                    const auto target = graph.target(e);
                    leaves.push_back({v, source == v ? target : source, e});
                    visited[index] = true;
                    for (auto endpoint : {source, target})
                        if (--degree[endpoint] == 1) pending.push_back(endpoint);
                }
            }
        }

        void findFlatComponents(std::vector<FlatComponent>& flat) {
            // Peel leaves first, then inspect the remaining unknown-only
            // connected components. Fixed nodes are terminals, not bridges.
            // This deliberately excludes any prescribed nonzero transfer,
            // fan, elevation head, or second fixed pressure boundary.
            const Vertex noAnchor=graph.vertexCount();
            std::vector<bool> seen(incident.size(),false);
            for (auto v : graph.vertices()) {
                if (!graph[v].calc_p || !degree[v] || seen[v]) continue;
                FlatComponent component{noAnchor, {v}, {}};
                bool eligible=true;
                seen[v]=true;
                for (std::size_t i=0;i<component.vertices.size();++i) {
                    const auto u=component.vertices[i];
                    for (const auto index : incident[u]) {
                        if (visited[index]) continue;
                        visited[index]=true;
                        const auto e=edges[index];
                        const auto& edge=graph[e];
                        if (!passive(edge) || edge.h_from!=0. || edge.h_to!=0.) eligible=false;
                        component.edges.push_back(e);
                        const auto a=graph.source(e), b=graph.target(e);
                        const auto other=a==u ? b : a;
                        if (graph[other].calc_p) {
                            if (!seen[other]) {
                                seen[other]=true;
                                component.vertices.push_back(other);
                            }
                        } else if (component.anchor==noAnchor) component.anchor=other;
                        else if (component.anchor!=other) eligible=false;
                    }
                }
                if (eligible && component.anchor!=noAnchor)
                    flat.push_back(std::move(component));
            }
        }
    };

public:
    explicit PassiveDeadEndReduction(Graph& graph) : graph_(graph) {
        Topology topology(graph);
        topology.peelLeaves(leaves_);
        topology.findFlatComponents(flat_);
        // Allocate the reduction first; no partial mutation if allocation fails.
        for (const auto& component : flat_) {
            for (auto v : component.vertices) graph[v].calc_p=false;
            for (auto e : component.edges) graph[e].current_enabled=false;
        }
        for (const auto& leaf : leaves_) {
            graph[leaf.vertex].calc_p = false;
            graph[leaf.edge].current_enabled = false;
        }
    }

    PassiveDeadEndReduction(const PassiveDeadEndReduction&) = delete;
    PassiveDeadEndReduction& operator=(const PassiveDeadEndReduction&) = delete;
    ~PassiveDeadEndReduction() { restore(); }

    void restore() noexcept {
        if (restored_) return;
        for (const auto& component : flat_) {
            for (auto v : component.vertices) graph_[v].calc_p=true;
            for (auto e : component.edges) graph_[e].current_enabled=true;
        }
        for (const auto& leaf : leaves_) {
            graph_[leaf.vertex].calc_p = true;
            graph_[leaf.edge].current_enabled = true;
        }
        restored_ = true;
    }

    bool empty() const { return leaves_.empty() && flat_.empty(); }

    // The original network and the coupled candidate share exactly the
    // same pressure recovery. A caller supplies the density of its state.
    template<class Density>
    bool expandPressures(PressureMap& pressures, double tolerance, Density density) {
        restore();
        bool accepted=true;
        // A single fixed anchor may change in wind continuation; use
        // its accepted pressure, not the value before the solve.
        for (const auto& component : flat_) {
            const double p=pressures.at(graph_[component.anchor].key);
            if (!std::isfinite(p)) accepted=false;
            for (auto v : component.vertices) pressures[graph_[v].key]=p;
            for (auto e : component.edges) {
                const double q=FlowCalculation::calculateUnifiedFlow(0.,graph_[e]);
                if (!std::isfinite(q) || q!=0.) accepted=false;
            }
        }
        for (auto it = leaves_.rbegin(); it != leaves_.rend(); ++it) {
            const auto& edge = graph_[it->edge];
            const bool isSource = graph_.source(it->edge) == it->vertex;
            const auto head = [&](auto v, double height) {
                return hydrostaticHead(density(v), height);
            };
            const double leafHead = head(it->vertex, isSource ? edge.h_from : edge.h_to);
            const double parentHead = head(it->parent, isSource ? edge.h_to : edge.h_from);
            const double parentTotal = pressures.at(graph_[it->parent].key) - parentHead;
            const double p = parentTotal + leafHead;
            pressures[graph_[it->vertex].key] = p;
            // Only floating-point cancellation may remain in the eliminated
            // branch law. Reject nonfinite or materially inconsistent recovery.
            const double dp = (p - leafHead) - parentTotal;
            const double q = FlowCalculation::calculateUnifiedFlow(isSource ? dp : -dp, edge);
            if (!std::isfinite(p) || !std::isfinite(q) || std::abs(q) > tolerance)
                accepted = false;
        }
        return accepted;
    }

    void expand(PressureSolveResult& result, double tolerance, double relativeTolerance = 0.0) {
        restore();
        if (!result.accepted || empty()) return;
        result.accepted=expandPressures(result.pressures,tolerance,[&](Vertex v) {
            const auto& node=graph_[v];
            return pressureDensity(node.current_t,node.current_x);
        });
        // Reduced flows already include exact zeros for the eliminated edges.
        // Recheck ALL original pressure unknowns, including the restored leaves.
        result.metrics = computePressureUnknownBalanceMetrics(
            result.balances, graph_, &result.flows, relativeTolerance);
        result.accepted = result.accepted && acceptMassBalance(result.metrics, tolerance, relativeTolerance);
    }

};

} // namespace ventilation
