#pragma once

#include <boost/pending/disjoint_sets.hpp>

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
    std::vector<Vertex> gauges_;

    // A prescribed flow carries no pressure information. Hold one pressure
    // per floating component, and verify its omitted balance in expand().
    std::vector<bool> pressureReferences(const std::vector<Edge>& edges) {
        const auto n = boost::num_vertices(graph_);
        boost::disjoint_sets_with_storage<> components(n+1);
        for (auto e : edges)
            if (!FlowCalculation::isFixedVolumeFlowEdge(graph_[e]))
                components.union_set(boost::source(e,graph_),boost::target(e,graph_));
        std::vector<bool> fixed(n);
        for (auto v : boost::make_iterator_range(boost::vertices(graph_)))
            if (!graph_[v].calc_p) components.union_set(v,n);
        for (auto v : boost::make_iterator_range(boost::vertices(graph_))) {
            if (components.find_set(v) != components.find_set(n)) {
                gauges_.push_back(v);
                components.union_set(v,n);
                fixed[v] = true;
            }
        }
        return fixed;
    }

public:
    explicit PassiveDeadEndReduction(Graph& graph, bool fixGauge = false) : graph_(graph) {
        std::vector<Edge> activeEdges;
        std::vector<std::vector<std::size_t>> incident(boost::num_vertices(graph));
        std::vector<std::size_t> degree(incident.size(), 0);
        std::vector<Vertex> pending;
        for (auto e : boost::make_iterator_range(boost::edges(graph))) {
            const auto& edge = graph[e];
            if (!edge.current_enabled ||
                (FlowCalculation::isFixedVolumeFlowEdge(edge) && edge.current_vol == 0.0) ||
                (!FlowCalculation::isFixedVolumeFlowEdge(edge) && edge.type == "fan" &&
                 edge.q_max == 0.0 && edge.q1 == 0.0)) continue;
            const auto index = activeEdges.size();
            activeEdges.push_back(e);
            for (auto v : {boost::source(e, graph), boost::target(e, graph)}) {
                incident[v].push_back(index);
                ++degree[v];
            }
        }
        const auto gauges = fixGauge ? pressureReferences(activeEdges) : std::vector<bool>(degree.size());
        std::vector<bool> removed(activeEdges.size(), false);
        for (auto v : boost::make_iterator_range(boost::vertices(graph)))
            if (degree[v] == 1) pending.push_back(v);
        for (std::size_t i = 0; i < pending.size(); ++i) {
            const auto v = pending[i];
            if (!graph[v].calc_p || gauges[v] || degree[v] != 1) continue;
            for (auto index : incident[v]) {
                if (removed[index]) continue;
                const auto e = activeEdges[index];
                const auto& edge = graph[e];
                if (FlowCalculation::isFixedVolumeFlowEdge(edge) ||
                    (edge.type != "simple_opening" && edge.type != "gap" &&
                     edge.type != "pressure_loss")) continue;
                const auto source = boost::source(e, graph);
                const auto target = boost::target(e, graph);
                leaves_.push_back({v, source == v ? target : source, e});
                removed[index] = true;
                for (auto endpoint : {source, target})
                    if (--degree[endpoint] == 1) pending.push_back(endpoint);
            }
        }
        // Peel leaves first, then inspect the remaining unknown-only
        // connected components. Fixed nodes are terminals, not bridges.
        // This deliberately excludes any prescribed nonzero transfer,
        // fan, elevation head, or second fixed pressure boundary.
        const Vertex noAnchor=boost::num_vertices(graph);
        std::vector<bool> seen(incident.size(),false), edgeSeen(activeEdges.size(),false);
        for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
            if (!graph[v].calc_p || gauges[v] || !degree[v] || seen[v]) continue;
            FlatComponent component{noAnchor, {v}, {}};
            bool eligible=true;
            seen[v]=true;
            for (std::size_t i=0;i<component.vertices.size();++i) {
                const auto u=component.vertices[i];
                for (const auto index : incident[u]) {
                    if (removed[index] || edgeSeen[index]) continue;
                    edgeSeen[index]=true;
                    const auto e=activeEdges[index];
                    const auto& edge=graph[e];
                    if (FlowCalculation::isFixedVolumeFlowEdge(edge) ||
                        (edge.type!="simple_opening" && edge.type!="gap" && edge.type!="pressure_loss") ||
                        edge.h_from!=0. || edge.h_to!=0.) eligible=false;
                    component.edges.push_back(e);
                    const auto a=boost::source(e,graph), b=boost::target(e,graph);
                    const auto other=a==u ? b : a;
                    if (graph[other].calc_p && !gauges[other]) {
                        if (!seen[other]) {
                            seen[other]=true;
                            component.vertices.push_back(other);
                        }
                    } else if (component.anchor==noAnchor) component.anchor=other;
                    else if (component.anchor!=other) eligible=false;
                }
            }
            if (eligible && component.anchor!=noAnchor)
                flat_.push_back(std::move(component));
        }
        // Allocate the reduction first; no partial mutation if allocation fails.
        for (auto v : gauges_) graph[v].calc_p = false;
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
        for (auto v : gauges_) graph_[v].calc_p = true;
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

    bool empty() const { return gauges_.empty() && leaves_.empty() && flat_.empty(); }

    void expand(PressureSolveResult& result, double tolerance, double relativeTolerance = 0.0) {
        expand(result,tolerance,relativeTolerance,[&](Vertex v) {
            return ventilation::pressureDensity(graph_[v].current_t,graph_[v].current_x);
        });
    }

    template<class Density>
    void expand(PressureSolveResult& result, double tolerance, double relativeTolerance, Density density) {
        restore();
        if (!result.accepted || empty()) return;
        // A single fixed anchor may change in wind continuation; use
        // its accepted pressure, not the value before the solve.
        for (const auto& component : flat_) {
            const double p=result.pressures.at(graph_[component.anchor].key);
            if (!std::isfinite(p)) result.accepted=false;
            for (auto v : component.vertices) result.pressures[graph_[v].key]=p;
            for (auto e : component.edges) {
                const double q=FlowCalculation::calculateUnifiedFlow(0.,graph_[e]);
                if (!std::isfinite(q) || q!=0.) result.accepted=false;
            }
        }
        for (auto it = leaves_.rbegin(); it != leaves_.rend(); ++it) {
            const auto& edge = graph_[it->edge];
            const bool isSource = boost::source(it->edge, graph_) == it->vertex;
            const double leafHead = density(it->vertex) *
                archenv::GRAVITY * (isSource ? edge.h_from : edge.h_to);
            const double parentHead = density(it->parent) *
                archenv::GRAVITY * (isSource ? edge.h_to : edge.h_from);
            const double parentTotal = result.pressures.at(graph_[it->parent].key) - parentHead;
            const double p = parentTotal + leafHead;
            result.pressures[graph_[it->vertex].key] = p;
            // Only floating-point cancellation may remain in the eliminated
            // branch law. Reject nonfinite or materially inconsistent recovery.
            const double dp = (p - leafHead) - parentTotal;
            const double q = FlowCalculation::calculateUnifiedFlow(isSource ? dp : -dp, edge);
            if (!std::isfinite(p) || !std::isfinite(q) || std::abs(q) > tolerance)
                result.accepted = false;
        }
        // Reduced flows already include exact zeros for the eliminated edges.
        // Recheck ALL original pressure unknowns, including the restored leaves.
        result.metrics = computePressureUnknownBalanceMetrics(
            result.balances, graph_, &result.flows, relativeTolerance);
        result.accepted = result.accepted && acceptMassBalance(result.metrics, tolerance, relativeTolerance);
    }

};

} // namespace ventilation
