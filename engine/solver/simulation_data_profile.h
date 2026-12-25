#pragma once

#include "vtsimnx_solver_timing.h"

#include <array>
#include <cstddef>

// Optional, bounded aggregate timings for #420. The CLI runs the timestep
// orchestration on one thread. Wall time of a parallel sub-solve is counted
// once, not summed across worker threads.
namespace simulation::data_profile {

enum class Phase : std::size_t {
    Other, Initialization, SeriesUpdate, RetryCapture, RetryRestore,
    StateCapture, StateRestore, PressureThermal, Humidity, Concentration,
    AirconControl, Convergence, Collect, Convert, Diagnostics, Write,
    CloseFiles, NewtonTrial, NewtonEval, NewtonWater, NewtonWaterTerms,
    NewtonSensitivity, NewtonCoilWater, NewtonStep, Count
};

inline constexpr std::array<const char*, static_cast<std::size_t>(Phase::Count)> names{
    "other", "initialization", "series_update", "retry_capture", "retry_restore",
    "state_capture", "state_restore", "pressure_thermal", "humidity", "concentration",
    "aircon_control", "convergence", "collect", "convert", "diagnostics", "write",
    "close_files", "newton_trial", "newton_eval", "newton_water", "newton_water_terms",
    "newton_sensitivity", "newton_coil_water", "newton_step"
};

class Timer;
struct Profile {
    bool enabled = false;
    std::array<double, names.size()> exclusiveMs{};
    Timer* current = nullptr;
};
inline thread_local Profile profile;

inline void reset(bool enabled) { profile = Profile{}; profile.enabled = enabled; }

class Timer {
public:
    explicit Timer(Phase phase) : phase_(phase) {
        if (!profile.enabled) return;
        active_ = true;
        parent_ = profile.current;
        profile.current = this;
        start_ = std::chrono::steady_clock::now();
    }
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
    ~Timer() {
        if (!active_) return;
        const auto elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start_).count();
        // Subtract nested work (e.g. conversion from collection). Unclassified
        // work remains in Other instead of being presented as physical solve.
        profile.exclusiveMs[static_cast<std::size_t>(phase_)] += elapsed - childMs_;
        profile.current = parent_;
        if (parent_) parent_->childMs_ += elapsed;
    }
private:
    Phase phase_;
    bool active_ = false;
    Timer* parent_ = nullptr;
    std::chrono::steady_clock::time_point start_{};
    double childMs_ = 0.0;
};

inline void append(TimingList& timings) {
    if (!profile.enabled) return;
    for (std::size_t i = 0; i < names.size(); ++i)
        timings.push_back({std::string("data_profile_") + names[i], profile.exclusiveMs[i], ""});
}

} // namespace simulation::data_profile
