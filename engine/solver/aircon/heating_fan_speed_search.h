#pragma once

#include "simulation_error.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <array>
#include <sstream>
#include <iomanip>
#include <limits>

namespace aircon::airflow {

// A small positive drift can turn upwards without triggering the alternating
// temperature detector. Track consecutive increases at the same vertex only.
// This schedules another fan trial, never acceptance of the current state.
struct HeatingOutletDrift {
    bool update(std::size_t iteration, std::size_t vertex, double change, double tolerance) {
        if (!std::isfinite(change) || change <= 10 * tolerance) {
            *this = {};
            return false;
        }
        increases = iteration == lastIteration + 1 && vertex == lastVertex && previous > 0 && change > previous
            ? increases + 1 : 0;
        previous = change;
        lastIteration = iteration;
        lastVertex = vertex;
        return iteration >= 20 && increases >= 4;
    }

private:
    std::size_t lastIteration = 0, lastVertex = 0;
    double previous = 0.0;
    unsigned increases = 0;
};

// Numerical continuation never interprets a rejected PTX iterate as a
// load or capacity observation. Only accepted points define the signed
// sensible-load command residual. A rejected point changes the next
// numerical sample; it cannot authorize acceptance of a different speed.
class FanCommandContinuation {
public:
    bool active() const { return active_; }

    std::optional<double> reject(double speed) {
        if (!std::isfinite(speed) || speed < 0. || speed > 1.) return std::nullopt;
        trace('R', speed, std::numeric_limits<double>::quiet_NaN());
        rejected_ = speed;
        if (!active_) {
            if (speed >= 1.) return std::nullopt;
            active_ = true;
            return 1.;
        }
        if (!accepted_) return std::nullopt;
        const double next = (*accepted_ + speed) / 2.;
        if (next == speed || next == *accepted_) return std::nullopt;
        return next;
    }

    double propose(double speed, double requested, double tolerance) {
        trace('A', speed, requested);
        accepted_ = speed;
        if (rejected_ && speed == *rejected_) rejected_.reset();
        const double residual = requested - speed;
        if (std::abs(residual) <= tolerance &&
            std::abs(requested*requested - speed*speed) <= tolerance) return speed;
        if (residual > 0.) positive_ = speed;
        else negative_ = speed;
        double next = requested;
        if (positive_ && negative_)
            next = (*positive_ + *negative_) / 2.;
        // A failed sample is not a physical bound. Approach it from the
        // last accepted solution rather than repeating a discontinuous jump.
        if (rejected_ && (*rejected_-speed)*(next-*rejected_) >= 0. &&
            (next-speed)*(*rejected_-speed) > 0.)
            next = (speed + *rejected_) / 2.;
        if (next == speed)
            throw simulation::Error(simulation::ErrorCode::AirconMaxIterations,
                stalledMessage(speed, requested, tolerance));
        return next;
    }

private:
    // Diagnostic-only ring of accepted command requests and numerical
    // rejections. The search uses none of these observations for decisions.
    struct TracePoint { char kind = '?'; double speed = 0., requested = 0.; };
    std::array<TracePoint,12> history_{};
    std::size_t historyCount_ = 0;
    void trace(char kind, double speed, double requested) {
        history_[historyCount_ % history_.size()] = {kind,speed,requested};
        ++historyCount_;
    }
    std::string stalledMessage(double speed, double requested, double tolerance) const {
        const auto value = [](const std::optional<double>& point) {
            return point.value_or(std::numeric_limits<double>::quiet_NaN());
        };
        std::ostringstream os;
        os << std::setprecision(std::numeric_limits<double>::max_digits10)
           << "Fan command continuation stalled with nonzero sensible-load residual"
           << " speed=" << speed << " requested=" << requested
           << " residual=" << requested-speed << " tolerance=" << tolerance
           << " positive=" << value(positive_) << " negative=" << value(negative_)
           << " rejected=" << value(rejected_) << " history=";
        for (std::size_t i=historyCount_-std::min(historyCount_,history_.size());i<historyCount_;++i) {
            const auto& p=history_[i % history_.size()];
            os << p.kind << '(' << p.speed << ',' << p.requested << ");";
        }
        return os.str();
    }
    bool active_ = false;
    std::optional<double> accepted_, rejected_, positive_, negative_;
};

// One timestep, one heating fan. Transfer control to the outer solve when
// the predictor and corrector repeatedly undo each other's updates.
class HeatingFanSpeedSearch {
public:
    void beginIteration() {
        // A skipped airflow evaluation means another control stage took over.
        if (!evaluated_ && !numerical_.active()) *this = HeatingFanSpeedSearch{};
        evaluated_ = false;
        predictorIncreased_ = false;
    }

    bool numericalRecoveryActive() const { return numerical_.active(); }
    void clearNumericalRecovery() { numerical_ = {}; }
    std::optional<double> rejectNumericalSpeed(double speed) { return numerical_.reject(speed); }
    double proposeNumericalSpeed(double speed, double requested, double tolerance) {
        return numerical_.propose(speed, requested, tolerance);
    }

    void recordPredictorIncrease() { predictorIncreased_ = true; }
    bool ownsSpeed() const { return active_; }

    // A rejected heating trial gives a speed bound but no usable heat-load residual.
    std::optional<double> rejectTrialSpeed(double speed) {
        if (!active_ || speed >= 1.0) return std::nullopt;
        rejectedSpeed_ = std::max(rejectedSpeed_.value_or(0.0), speed);
        if (positiveResidualSpeed_ && *positiveResidualSpeed_ <= *rejectedSpeed_)
            positiveResidualSpeed_.reset();
        if (negativeResidualSpeed_ && *negativeResidualSpeed_ <= *rejectedSpeed_)
            negativeResidualSpeed_.reset();
        const double upper = negativeResidualSpeed_.value_or(1.0);
        return upper - *rejectedSpeed_ <= speedTolerance_
            ? upper : (*rejectedSpeed_ + upper) / 2;
    }

    // A missing proposal leaves ordinary control in charge. Returning the
    // current ratio accepts the search residual without changing the curve.
    std::optional<double> proposeSpeed(double speed, double requested, bool minimumProcess) {
        if (minimumProcess != minimumProcess_) {
            // The residual belongs to a different operating regime. Keep
            // ownership of the speed, but discard the previous bracket.
            positiveResidualSpeed_.reset();
            negativeResidualSpeed_.reset();
            resetConflictTracking();
        }
        minimumProcess_ = minimumProcess;
        evaluated_ = true;
        const double residual = requested - speed;
        if (std::abs(residual) <= speedTolerance_) {
            // A damped midpoint can be inside the predictor band while the
            // final fan curve still needs correction. Keep just the alternating
            // streak for one such pass at the same minimum command.
            if (!active_ && minimumProcess && previousConflict_ && !predictorIncreased_ &&
                residual < 0.0 && lastRequest_ && requested == *lastRequest_) {
                previousConflict_ = false;
                conflicts_ = reversals_ = previousDirection_ = 0;
                return std::nullopt;
            }
            resetConflictTracking();
            return active_ ? std::optional<double>{speed} : std::nullopt;
        }
        if (!active_) {
            const int direction = residual > 0 ? 1 : -1;
            const bool conflict = predictorIncreased_ && direction < 0;
            conflicts_ = conflict ? conflicts_ + 1 : 0;
            // A midpoint followed by the load command can produce a predictor
            // conflict every other pass, always with a negative residual.
            if (direction > 0 || !minimumProcess || (lastRequest_ &&
                std::abs(*lastRequest_ - requested) > speedTolerance_)) {
                alternatingConflicts_ = 0;
            } else if (conflict) {
                alternatingConflicts_ = previousConflict_ ? 1 : alternatingConflicts_ + 1;
            } else if (!previousConflict_) {
                alternatingConflicts_ = 0;
            }
            previousConflict_ = conflict;
            lastRequest_ = requested;
            if (previousDirection_ && previousDirection_ != direction) ++reversals_;
            previousDirection_ = direction;
            constexpr int repeatedConflicts = 6;
            constexpr int repeatedReversals = 4;
            if (conflicts_ < repeatedConflicts && alternatingConflicts_ < repeatedConflicts &&
                reversals_ < repeatedReversals) return std::nullopt;
            active_ = true;
        }

        // With only one sign, evaluate the command implied by the load.
        // Once both signs are available, stay inside the bracket.
        if (residual > 0) positiveResidualSpeed_ = speed;
        else negativeResidualSpeed_ = speed;
        if (rejectedSpeed_) {
            const double lower = std::max(*rejectedSpeed_, positiveResidualSpeed_.value_or(0.0));
            if (negativeResidualSpeed_ && *negativeResidualSpeed_ > lower) {
                // Within tolerance of the infeasible range, keep a solved speed.
                return *negativeResidualSpeed_ - lower <= speedTolerance_
                    ? *negativeResidualSpeed_ : (lower + *negativeResidualSpeed_) / 2;
            }
            if (requested <= *rejectedSpeed_) return (*rejectedSpeed_ + 1.0) / 2;
        }
        if (!positiveResidualSpeed_ || !negativeResidualSpeed_) return requested;
        const double midpoint = (*positiveResidualSpeed_ + *negativeResidualSpeed_) / 2;
        if (midpoint == *positiveResidualSpeed_ || midpoint == *negativeResidualSpeed_) {
            throw simulation::Error(simulation::ErrorCode::AirconMaxIterations,
                                    "Heating fan speed bracket stalled before residual convergence");
        }
        return midpoint;
    }

private:
    void resetConflictTracking() {
        previousDirection_ = 0;
        reversals_ = 0;
        conflicts_ = 0;
        alternatingConflicts_ = 0;
        previousConflict_ = false;
        lastRequest_.reset();
    }

    FanCommandContinuation numerical_;
    static constexpr double speedTolerance_ = 0.001;
    std::optional<double> positiveResidualSpeed_, negativeResidualSpeed_, rejectedSpeed_;
    int conflicts_ = 0;
    int alternatingConflicts_ = 0;
    bool previousConflict_ = false;
    std::optional<double> lastRequest_;
    int reversals_ = 0;
    int previousDirection_ = 0;
    bool predictorIncreased_ = false;
    bool minimumProcess_ = false;
    bool evaluated_ = false;
    bool active_ = false;
};
} // namespace aircon::airflow
