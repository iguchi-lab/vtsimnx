#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <string_view>

namespace beta_coupling {

inline bool usesHvacLoads(std::string_view mode) {
    return mode == "newton_hvac" || mode == "auto_hvac" || mode == "sequential_hvac";
}

// Base decisions on the simulated state, never elapsed wall time. Active ducts
// need ordinary airflow trials unless the joint fan solve is enabled.
// Back off independently for each state after repeated unsuccessful trials.
class AutoHvac {
public:
    enum class State { Idle, Single, Multiple, Duct };
    static const char* name(State s) {
        switch (s) {
            case State::Idle: return "idle";
            case State::Single: return "single";
            case State::Multiple: return "multiple";
            case State::Duct: return "duct";
        }
        return "unknown";
    }

    bool choose(State s, bool ductNewton = false) const {
        return (s != State::Duct || ductNewton) && histories[static_cast<std::size_t>(s)].remaining == 0;
    }

    // Count only completed steps of this state. After two misses probe again
    // after 4, 8, 16, then 32 occurrences. One success restores normal use.
    void observe(State s, bool attempted, bool solved) {
        auto& h = histories[static_cast<std::size_t>(s)];
        if (h.remaining) { --h.remaining; return; }
        if (!attempted) return;
        if (solved) { h = {}; return; }
        if (!h.missed) { h.missed = true; return; }
        h.remaining = h.delay;
        h.delay = std::min(32u, 2 * h.delay);
    }

private:
    struct History {
        bool missed = false;
        unsigned remaining = 0;
        unsigned delay = 4;
    };
    std::array<History,4> histories{};
};

} // namespace beta_coupling
