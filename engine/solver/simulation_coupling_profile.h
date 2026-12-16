#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <vector>
#include <utility>
#include <nlohmann/json.hpp>

namespace simulation {

// Per-timestep diagnostic only. Never use these observations as a cache key.
struct CouplingProfile {
    struct Totals {
        std::size_t count = 0;
        double pressureMs = 0, thermalMs = 0;
        void add(const Totals& t) {
            count += t.count;
            pressureMs += t.pressureMs;
            thermalMs += t.thermalMs;
        }
    };
    std::map<std::string, Totals> groups;
    std::vector<double> temperature, boundary, branch, pressure, transport;
    bool seen = false;
    struct Peak {
        std::string key;
        double delta = 0;
        void consider(const std::string& name, double value) {
            if (std::abs(value) > std::abs(delta)) {
                key = name;
                delta = value;
            }
        }
    };
    static constexpr size_t traceLimit = 100000;
    std::vector<nlohmann::json> rows;
    size_t omitted = 0;
    static bool tracing() {
        static const bool on = [] {
            const auto* s = std::getenv("VTSIMNX_COUPLING_TRACE");
            return s && std::string_view(s) == "1";
        }();
        return on;
    }
    void record(nlohmann::json row) {
        if (rows.size() < traceLimit) rows.push_back(std::move(row));
        else ++omitted;
    }
    static bool enabled() {
        static const bool on = [] {
            const auto* s = std::getenv("VTSIMNX_COUPLING_PROFILE");
            return s && std::string_view(s) == "1";
        }();
        return on || tracing();
    }
    void merge(const CouplingProfile& step, size_t timestep) {
        omitted += step.omitted;
        for (const auto& row : step.rows) {
            if (rows.size() == traceLimit) { ++omitted; continue; }
            rows.push_back(row);
            rows.back().push_back(timestep);
        }
        for (const auto& entry : step.groups) groups[entry.first].add(entry.second);
    }
    nlohmann::json json() const {
        auto out = nlohmann::json::object();
        for (const auto& [key, t] : groups)
            out[key] = {{"calls", t.count}, {"pressure_ms", t.pressureMs}, {"thermal_ms", t.thermalMs}};
        if (!rows.empty()) {
            out["trace"] = {{"columns", {"outer", "inner", "cause", "blockers", "refined", "alpha",
                "pressure_node", "dp_Pa", "temperature_node", "dt_K", "comparable",
                "branch", "dq_m3_s", "pressure_branch", "dp_branch_m3_s",
                "temperature_branch", "dt_branch_m3_s", "max_dp_Pa", "max_dt_K",
                "tol_p_Pa", "tol_t_K", "step_1based"}}, {"rows", rows}, {"omitted", omitted}};
        }
        return out;
    }
};

} // namespace simulation
