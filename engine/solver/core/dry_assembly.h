#pragma once

#include "core/thermal/thermal_direct_internal.h"

namespace ThermalSolverLinearDirect::detail {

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
    std::vector<Vertex> retained, walls, thermalIndex;
    std::vector<std::pair<Vertex, Vertex>> ventilationLinks;
    std::vector<Link> links;
    std::vector<ControlRow> controlRows;
    std::vector<bool> extra, calculated, layer, coil, touchesVent;
    int np = 0;
    bool valid = false;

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

    // A single ordered pass on hits preserves the original accumulation
    // order, including parallel links. A miss discards the partial RHS.
    bool refresh(const Graph& tg) {
        for (const auto& r : controlRows) {
            full.A[r.index] = r.values;
            full.colIndices[r.index] = r.columns;
        }
        for (auto v : tg.vertices())
            if (row[v] >= 0) full.b[row[v]] = tg[v].heat_source;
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
            const int i = row[s.a], j = row[s.b];
            if (s.type == "heat_generation") {
                if (i >= 0) full.b[i] -= ep.current_heat_generation;
                if (j >= 0) full.b[j] += ep.current_heat_generation;
            } else {
                if (s.coefficient != ep.conductance) return false;
                if (i >= 0 && j < 0) full.b[i] += s.coefficient * tg[s.b].current_t;
                if (j >= 0 && i < 0) full.b[j] += s.coefficient * tg[s.a].current_t;
            }
        }
        return true;
    }
};
} // namespace ThermalSolverLinearDirect::detail
