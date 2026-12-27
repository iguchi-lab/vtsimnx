#pragma once

#include "core/thermal/thermal_direct_internal.h"
#include "core/thermal/thermal_edge_physics.h"

#include <algorithm>
#include <memory>

namespace ThermalSolverLinearDirect::detail {

struct DryWallCache;

// Owned by one thermal network. Persistent matching uses indices only.
// Rebind dynamic balance edges on every pass before using them.
struct DryAssembly {
    using Type = EdgeProperties::TypeCode;
    struct Link {
        Vertex a, b;
        double coefficient;
        Type type;
        bool enabled, airCapacity;
    };
    struct ControlRow {
        int index;
        std::vector<double> values;
        std::vector<int> columns;
    };
    LinearSystem full;
    std::vector<int> row, pi, ti;
    // Inverse of row. The first nt entries are the reduced temperature
    // variables, followed by eliminated walls in their original order.
    std::vector<Vertex> vertexAtRow, thermalIndex;
    int nt = 0;
    std::size_t wallCount() const { return vertexAtRow.size() - nt; }

    void resetHeatSource(const Graph& tg, std::size_t i,
                         const std::vector<double>* appliedPhaseHeat = nullptr) {
        const auto v = vertexAtRow[i];
        full.b[i] = tg[v].heat_source;
        if (appliedPhaseHeat) full.b[i] -= appliedPhaseHeat->at(v);
    }

    std::vector<std::pair<Vertex, Vertex>> ventilationLinks;
    std::vector<Link> links;
    std::vector<ControlRow> controlRows;
    struct TemperatureNode {
        VertexProperties::TypeCode type;
        bool calculated;
    };
    std::vector<TemperatureNode> nodes;
    std::vector<bool> extra;
    int np = 0;
    bool valid = false;

    // Reduced PTX only. Wall rows hold conduction alone, so their matrix and
    // factor survive while every heat edge is unchanged. Rows touching air
    // carry the current humidity and are assembled on each trial.
    std::shared_ptr<DryWallCache> wetWalls;
    // Air-capacity edges in graph order; fixed for one network revision.
    std::vector<Edge> airEdges;
    std::uint64_t airRevision = 0;
    bool airIndexed = false;
    const std::vector<Edge>& airCapacityEdges(const Graph& tg, std::uint64_t revision) {
        if (!airIndexed || airRevision != revision) {
            airEdges.clear();
            for (auto e : tg.edges())
                if (thermal_edge_physics::isAirCapacityEdge(tg,e)) airEdges.push_back(e);
            airRevision = revision;
            airIndexed = true;
        }
        return airEdges;
    }

    void indexTemperatureRows(const Graph& tg, const Graph& vg, const std::vector<bool>& touchesVent) {
        row.assign(tg.vertexCount(), -1);
        for (auto v : tg.vertices()) {
            nodes.push_back({tg[v].getTypeCode(), tg[v].calc_t});
            if (tg[v].calc_t || extra[v]) vertexAtRow.push_back(v);
        }
        const auto firstWall = std::stable_partition(vertexAtRow.begin(), vertexAtRow.end(),
            [&](Vertex v) { return touchesVent[v] || nodes[v].type != VertexProperties::TypeCode::Layer; });
        nt = static_cast<int>(firstWall - vertexAtRow.begin());
        for (std::size_t i = 0; i < vertexAtRow.size(); ++i)
            row[vertexAtRow[i]] = static_cast<int>(i);
        for (auto v : vg.vertices()) {
            const auto thermal = thermalIndex[v];
            if (touchesVent[thermal]) ti[v] = row[thermal];
        }
    }

    // Extra HRV rows are resolved from the current configuration by the
    // caller. A different OA/RA or efficiency only changes the control rows.
    bool matchesTopology(const Graph& vg, const Graph& tg, const std::vector<bool>& auxiliary) const {
        if (!valid || extra != auxiliary || row.size() != tg.vertexCount() ||
            pi.size() != vg.vertexCount() ||
            ventilationLinks.size() != vg.edgeCount()) return false;
        for (auto v : vg.vertices()) {
            if (vg[v].calc_p != (pi[v] >= 0) || vg[v].key != tg[thermalIndex[v]].key)
                return false;
        }
        std::size_t k = 0;
        for (auto e : vg.edges()) {
            if (ventilationLinks[k++] != std::make_pair(vg.source(e),vg.target(e)))
                return false;
        }
        for (auto v : tg.vertices()) {
            if (nodes[v].calculated != tg[v].calc_t || nodes[v].type != tg[v].getTypeCode())
                return false;
        }
        return true;
    }

    bool matches(const Graph& vg, const Graph& tg, const std::vector<bool>& auxiliary) const {
        return links.size() == tg.edgeCount() && matchesTopology(vg,tg,auxiliary);
    }

    // The reduced equations use the opposite sign from DirectT. Keep
    // diagonal-first insertion so a cache hit and rebuild sum in the same order.
    void addHeatEdge(const Graph& tg, Edge e, const Link& link, int rebuildRows,
                     const thermal_edge_physics::MoistAssembleContext* moist) {
        const auto a = link.a, b = link.b;
        const int ia = row[a], ib = row[b];
        const bool storage = moist && moist->enabled && link.airCapacity;
        if (link.type == Type::Conductance && !storage && ia >= rebuildRows && ib >= rebuildRows) return;
        if (a == b && link.type == Type::HeatGeneration) return;
        for (Vertex v : {a,b}) {
            const int i = row[v];
            if (i < 0) continue;
            const auto add = [&](Vertex col, double coeff) {
                const int j = row[col];
                if (j < 0) full.b[i] -= coeff * tg[col].current_t;
                else if (i < rebuildRows) {
                    full.A[i].push_back(coeff);
                    full.colIndices[i].push_back(j);
                }
            };
            if (link.type == Type::Conductance && !storage)
                thermal_edge_physics::addConductionPair(v, v == a ? b : a, link.coefficient, add);
            else
                thermal_edge_physics::assembleEdgeAtNode(tg, e, v, -1., add,
                    [&](double rhs) { full.b[i] += rhs; }, moist);
        }
    }

    // PT retains the full matrix, PTX only the wall block. Both must
    // update boundary loads and reject changed coefficients in graph order.
    bool refreshEdges(const Graph& tg, const thermal_edge_physics::MoistAssembleContext* moist) {
        std::size_t k = 0;
        for (auto e : tg.edges()) {
            const auto& s = links[k++];
            const auto& ep = tg[e];
            if (s.a != tg.source(e) || s.b != tg.target(e) || s.type != ep.getTypeCode()) return false;
            if (!moist) {
                auto& balance = full.constantRows.balanceEdges[k-1];
                if (!balance.plainConduction) balance.edge = e;
                if (s.type == Type::Advection) continue;
            }
            if (s.enabled != ep.current_enabled) return false;
            if (!s.enabled || s.type == Type::Advection) continue;
            if (s.type == Type::Conductance && s.coefficient != ep.conductance) return false;
            if (moist && moist->enabled && s.airCapacity &&
                row[thermal_edge_physics::airVertexOfCapacityEdge(tg,e)] >= nt) return false;
            addHeatEdge(tg, e, s, moist ? nt : 0, moist);
        }
        return true;
    }

    // A single ordered pass on hits preserves the original accumulation
    // order, including parallel links. A miss discards the partial RHS.
    bool refresh(const Graph& tg) {
        for (const auto& r : controlRows) {
            full.A[r.index] = r.values;
            full.colIndices[r.index] = r.columns;
        }
        for (std::size_t i = 0; i < vertexAtRow.size(); ++i) resetHeatSource(tg, i);
        return refreshEdges(tg, nullptr);
    }
};
} // namespace ThermalSolverLinearDirect::detail
