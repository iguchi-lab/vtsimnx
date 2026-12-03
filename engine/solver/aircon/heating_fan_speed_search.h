#pragma once

#include "simulation_error.h"

#include <cmath>
#include <vector>
#include <optional>

namespace aircon::airflow {

// One timestep, one heating fan. Ordinary control keeps its original update
// until speed, residual and load repeat for three consecutive periods.
class HeatingFanSpeedSearch {
public:
    void beginIteration() {
        if (!observed_ && !history_.empty()) *this = HeatingFanSpeedSearch{};
        observed_ = false;
    }

    bool holdsSpeed(bool minimumProcess) const {
        return active_ && minimumProcess == minimumProcess_;
    }

    std::optional<double> nextSpeed(double speed, double requested, double heatW,
                                    bool minimumProcess) {
        if (minimumProcess != minimumProcess_) *this = HeatingFanSpeedSearch{};
        minimumProcess_ = minimumProcess;
        observed_ = true;
        const double residual = requested - speed;
        history_.push_back({speed, residual, heatW});
        if (history_.size() > 3 * maxPeriod) history_.erase(history_.begin());

        constexpr double speedTolerance = 0.001;
        if (!active_) {
            if (std::abs(residual) <= speedTolerance || !repeats()) return std::nullopt;
            active_ = true;
        }
        if (std::abs(residual) <= speedTolerance) return speed;

        // With only one sign, evaluate the command implied by the load.
        // Once both signs are available, stay inside the bracket.
        if (residual > 0) positive_ = speed;
        else negative_ = speed;
        if (!positive_ || !negative_) return requested;
        const double midpoint = (*positive_ + *negative_) / 2;
        if (midpoint == *positive_ || midpoint == *negative_) {
            throw simulation::Error(simulation::ErrorCode::AirconMaxIterations,
                                    "Heating fan speed bracket stalled before residual convergence");
        }
        return midpoint;
    }

private:
    struct Sample { double speed, residual, heatW; };
    static constexpr std::size_t maxPeriod = 4;

    bool repeats() const {
        const auto n = history_.size();
        for (std::size_t period = 1; period <= maxPeriod && 3 * period <= n; ++period) {
            bool matched = true;
            for (auto i = n - 2 * period; i < n; ++i) {
                const auto& a = history_[i];
                const auto& b = history_[i - period];
                if (std::abs(a.speed - b.speed) >= 1e-5 ||
                    std::abs(a.residual - b.residual) >= 1e-5 ||
                    std::abs(a.heatW - b.heatW) >= 0.1) {
                    matched = false;
                    break;
                }
            }
            if (matched) return true;
        }
        return false;
    }

    std::vector<Sample> history_;
    std::optional<double> positive_, negative_;
    bool minimumProcess_ = false;
    bool observed_ = false;
    bool active_ = false;
};
} // namespace aircon::airflow
