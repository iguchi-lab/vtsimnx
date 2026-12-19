#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <string_view>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>

namespace simulation {

// One entry per outer pass, including passes rejected after controller acceptance.
// Only the final timestep attempt survives TimestepSolveMetrics::reset().
struct AirconProfile {
    using Json = nlohmann::json;
    static constexpr std::size_t limit = 50000;
    static int level() {
        static const int value = [] {
            const char* flag = std::getenv("VTSIMNX_AIRCON_PROFILE");
            const std::string_view mode = flag ? flag : "";
            return mode == "2" ? 2 : (mode == "1" ? 1 : 0);
        }();
        return value;
    }
    static bool enabled() { return level() != 0; }

    // Level 1 retains the original row layout and does not read the clock.
    struct Timer {
        using Clock = std::chrono::steady_clock;
        Clock::time_point start{};
        void restart() {
            if (level() == 2) start = Clock::now();
        }
        double elapsedMs() const {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        }
        void stampDiscarded(Json& event) const {
            if (level() == 2) event["discarded_attempt_ms"] = elapsedMs();
        }
    };
    Timer pass;
    std::vector<Json> rows;
    std::size_t omitted = 0;
    std::size_t heatSpeedTrials = 0;
    std::array<double, 3> stageMs{};
    std::size_t boosts = 0, heatingRetries = 0;
    unsigned reasons = 0;
    Json units;

    void begin() {
        pass.restart();
        stageMs = {{-1, -1, -1}};
        boosts = heatingRetries = reasons = 0;
        units = Json::array();
    }
    void record(Json row) {
        if (rows.size() >= limit) { ++omitted; return; }
        if (level() == 2) row.push_back(pass.elapsedMs());
        rows.push_back(std::move(row));
    }
    void merge(const AirconProfile& step, std::size_t timestep) {
        omitted += step.omitted;
        heatSpeedTrials += step.heatSpeedTrials;
        for (const auto& row : step.rows) {
            if (rows.size() >= limit) { ++omitted; continue; }
            rows.push_back(row);
            rows.back().push_back(timestep);
        }
    }
    Json json() const {
        Json result = {{"columns", {"outer", "exit", "reason_mask", "inner", "boosts", "heating_retries",
                              "pressure_ms", "thermal_ms", "humidity_ms", "onoff_ms",
                              "capacity_humidity_ms", "duct_ms", "units", "step_1based"}},
                {"unit_columns", {"key", "mode", "control", "on_before", "state_before",
                    "requested_C", "effective_before_C", "required_W", "outlet_C", "x_before",
                    "on_after", "state_after", "effective_after_C", "x_after", "proposal_mask",
                    "processed_W", "max_W", "fan_m3_s", "target_m3_s"}},
                {"rows", rows}, {"omitted", omitted}, {"heat_speed_trials", heatSpeedTrials}};
        if (level() == 2) {
            auto& columns = result["columns"];
            columns.insert(columns.end() - 1, "pass_ms");
        }
        return result;
    }
};

} // namespace simulation
