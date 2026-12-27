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
    struct Link {
        Vertex a, b;
        std::string type;
        double coefficient;
        bool enabled;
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
    std::vector<bool> extra, calculated, layer, coil;
    int np = 0;
    bool valid = false;

    // Reduced PTX only. Wall rows hold conduction alone, so their matrix and
    // factor survive while every heat edge is unchanged. Rows touching air
    // carry the current humidity and are assembled on each trial.
    struct WetLink {
        Vertex a, b;
        EdgeProperties::TypeCode type;
        double coefficient;
        bool enabled, airCapacity;
    };
    std::vector<WetLink> wetLinks;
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
            calculated.push_back(tg[v].calc_t);
            layer.push_back(tg[v].type == "layer");
            coil.push_back(tg[v].type == "aircon");
            if (tg[v].calc_t || extra[v]) vertexAtRow.push_back(v);
        }
        const auto firstWall = std::stable_partition(vertexAtRow.begin(), vertexAtRow.end(),
            [&](Vertex v) { return touchesVent[v] || !layer[v]; });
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
            if (calculated[v] != tg[v].calc_t || coil[v] != (tg[v].type == "aircon") ||
                layer[v] != (tg[v].type == "layer"))
                return false;
        }
        return true;
    }

    bool matches(const Graph& vg, const Graph& tg, const std::vector<bool>& auxiliary) const {
        return links.size() == tg.edgeCount() && matchesTopology(vg,tg,auxiliary);
    }

    // DirectT assembles net inflow. The reduced equations store the
    // opposite sign. Cached rows still need every known-temperature term.
    void addHeatEdge(const Graph& tg, Edge e, Vertex a, Vertex b, int rebuildRows,
                     const thermal_edge_physics::MoistAssembleContext* moist = nullptr) {
        const int ia = row[a], ib = row[b];
        const bool conduction = tg[e].getTypeCode() == EdgeProperties::TypeCode::Conductance;
        if (conduction && !moist && ia >= rebuildRows && ib >= rebuildRows) return;
        if (a == b && !conduction) return; // A source paired with its own sink cancels.
        for (Vertex v : {a,b}) {
            const int i = row[v];
            if (i < 0) continue;
            thermal_edge_physics::assembleEdgeAtNode(tg, e, v, -1.,
                [&](Vertex col, double coeff) {
                    const int j = row[col];
                    if (j < 0) full.b[i] -= coeff * tg[col].current_t;
                    else if (i < rebuildRows) {
                        full.A[i].push_back(coeff);
                        full.colIndices[i].push_back(j);
                    }
                }, [&](double rhs) { full.b[i] += rhs; }, moist);
        }
    }

    // A single ordered pass on hits preserves the original accumulation
    // order, including parallel links. A miss discards the partial RHS.
    bool refresh(const Graph& tg) {
        for (const auto& r : controlRows) {
            full.A[r.index] = r.values;
            full.colIndices[r.index] = r.columns;
        }
        for (std::size_t i = 0; i < vertexAtRow.size(); ++i) resetHeatSource(tg, i);
        std::size_t k = 0;
        for (auto e : tg.edges()) {
            const auto& s = links[k++];
            const auto& ep = tg[e];
            if (s.a != tg.source(e) || s.b != tg.target(e) ||
                s.type != ep.type) return false;
            auto& balance = full.constantRows.balanceEdges[k-1];
            if (!balance.plainConduction) balance.edge = e;
            if (s.type == "advection") continue;
            if (s.enabled != ep.current_enabled) return false;
            if (!s.enabled) continue;
            if (s.type != "heat_generation" && s.coefficient != ep.conductance) return false;
            addHeatEdge(tg, e, s.a, s.b, 0);
        }
        return true;
    }
};
} // namespace ThermalSolverLinearDirect::detail
