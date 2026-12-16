#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <string_view>

namespace beta_coupling {

inline bool usesHvacLoads(std::string_view mode) {
    return mode == "newton_hvac" || mode == "auto_hvac" || mode == "sequential_hvac";
}

// One observation per committed timestep, including any ordinary fallback.
// Each operating state owns independent rolling windows. No second solve
// just for timing and no history shared between simulation runs.
class AutoHvac {
    struct Window {
        std::array<double,15> samples{};
        std::size_t count = 0;
        void add(double ms) { samples[count++ % samples.size()] = ms; }
        double median() const {
            auto copy = samples;
            const auto n = std::min(count,copy.size());
            std::sort(copy.begin(),copy.begin()+n);
            return (copy[(n-1)/2]+copy[n/2])*0.5;
        }
    };
    struct History {
        Window ordinary, newton;
        bool preferNewton = false;
        unsigned misses = 0, cooldown = 0, sinceProbe = 0;

        bool choose() {
            if (cooldown) { --cooldown; return false; }
            // Sample both paths before comparing. Periodically test the
            // alternative so changes in load or machine speed can be learned.
            if (ordinary.count < 8 || newton.count < 8)
                return newton.count < ordinary.count;
            if (++sinceProbe >= 16) { sinceProbe = 0; return !preferNewton; }
            return preferNewton;
        }
        void observe(bool selected, bool solved, double ms) {
            (selected ? newton : ordinary).add(ms);
            if (selected) {
                misses = solved ? 0 : misses + 1;
                if (misses >= 2) {
                    cooldown = 32;
                    misses = sinceProbe = 0;
                    preferNewton = false;
                    return;
                }
            }
            if (cooldown || ordinary.count < 8 || newton.count < 8) return;
            const double seq = ordinary.median(), nx = newton.median();
            if (nx < 0.95 * seq) preferNewton = true;
            else if (seq < 0.95 * nx) preferNewton = false;
        }
    };
    std::array<History,4> histories{};
public:
    enum class State { Idle, Single, Multiple, Duct };
    bool choose(State s) { return histories[static_cast<std::size_t>(s)].choose(); }
    void observe(State s, bool selected, bool solved, double ms) {
        histories[static_cast<std::size_t>(s)].observe(selected,solved,ms);
    }
};

} // namespace beta_coupling
