#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>
#include <string>
#include <string_view>
#include <vector>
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
    static bool enabled() {
        static const bool on = [] {
            const auto* s = std::getenv("VTSIMNX_COUPLING_PROFILE");
            return s && std::string_view(s) == "1";
        }();
        return on;
    }
    void merge(const CouplingProfile& step) {
        for (const auto& entry : step.groups) groups[entry.first].add(entry.second);
    }
    nlohmann::json json() const {
        auto out = nlohmann::json::object();
        for (const auto& [key, t] : groups)
            out[key] = {{"calls", t.count}, {"pressure_ms", t.pressureMs}, {"thermal_ms", t.thermalMs}};
        return out;
    }
};

} // namespace simulation
