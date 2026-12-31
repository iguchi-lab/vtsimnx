#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

namespace aircon::operating_point {

// One cooling request serves starting, holding and airflow selection. A wet
// coil's latent requirement is not an independent, zero-sensible dehumidifier.
struct CoolingRequest {
    bool temperature = false;
    bool humidity = false;
    bool reheat = false;
    bool numericalTrial = false;
    bool mayCool = true;
    bool blocked = false;
    double sensibleW = 0.0;
    double latentW = 0.0;

    bool on() const {
        return !blocked && (reheat || (mayCool &&
            (temperature || humidity || numericalTrial)));
    }
    double coolingW() const { return std::max(0.0, sensibleW) + std::max(0.0, latentW); }
};

struct Score {
    // Control targets, separate from equation convergence tolerances.
    static constexpr double temperatureBandK = 0.1;
    static constexpr double humidityBandPoints = 0.1;
    double temperatureExcess = 0.0;
    double humidityExcess = 0.0;
    std::optional<double> powerW = std::nullopt;
    double overcoolingK = 0.;
    double humidityDeficit = 0.;
    bool unnecessarilyCold() const {
        return feasible() && !powerW && overcoolingK > temperatureBandK &&
            humidityDeficit > humidityBandPoints;
    }
    bool feasible() const {
        return temperatureExcess <= temperatureBandK && humidityExcess <= humidityBandPoints;
    }
    double temperatureShortfall() const { return std::max(0., temperatureExcess - temperatureBandK); }
    double humidityShortfall() const { return std::max(0., humidityExcess - humidityBandPoints); }
    bool acceptFirst() const { return feasible() && !powerW; }
};

// Prefer feasible operation. For reheat, compare electrical power and
// break exact ties by speed. A hot room must not win simply through lower RH.
inline bool better(const Score& a, const Score& b, double speedA = 1., double speedB = 1.) {
    if (a.feasible() != b.feasible()) return a.feasible();
    if (a.feasible()) {
        if (!a.powerW || !b.powerW) return false;
        if (*a.powerW == *b.powerW) return speedA < speedB;
        return *a.powerW < *b.powerW;
    }
    const double dt = a.temperatureShortfall() - b.temperatureShortfall();
    if (std::abs(dt) > 0.01) return dt < 0.;
    const double dh = a.humidityShortfall() - b.humidityShortfall();
    return dh < -0.01;
}

// Keep the command and its controller state together when restoring a solved point.
struct AirflowPoint {
    double ratio = 1.;
    double setpoint = 0.;
    bool on = true;
    bool humidityHold = false;
    bool capacityLimited = false;
    bool fanTrialDone = false;
};

struct AirflowSearch {
    bool initialized = false;
    bool stopTested = false;
    bool complete = false;
    bool restoring = false;
    bool expanded = false;
    bool warmRetried = false;
    double ratio = 1.0;
    double minimumRatio = 0.1;
    AirflowPoint bestPoint;
    Score best{std::numeric_limits<double>::infinity(),
               std::numeric_limits<double>::infinity()};
    std::vector<double> tried;
    std::vector<double> pending;

    void enqueue(double value) {
        const double r = std::clamp(value, minimumRatio, 1.0);
        for (double old : tried) if (std::abs(r-old) < 1e-3) return;
        for (double old : pending) if (std::abs(r-old) < 1e-3) return;
        pending.push_back(r);
    }

    template<class MayRemoveWater>
    void expand(MayRemoveWater mayRemoveWater) {
        expanded = true;
        enqueue(minimumRatio);
        for (double fraction : {.75, .5, .25, 0.}) {
            const double speed = std::pow(minimumRatio, fraction);
            if (mayRemoveWater(speed)) enqueue(speed);
        }
    }

    std::optional<AirflowPoint> nextPoint(Score score, const AirflowPoint& solved,
                                           AirflowPoint proposal, bool alternative,
                                           std::optional<double> fanSetpoint = std::nullopt,
                                           std::optional<double> requestedT = std::nullopt) {
        // A warm retry is only a candidate. If it reopens either demand,
        // restore the already solved feasible point, including its setpoint.
        if (warmRetried) {
            if (score.feasible() && score.overcoolingK <= best.overcoolingK) return std::nullopt;
            restoring = true;
            return bestPoint;
        }
        if (fanSetpoint || better(score, best, solved.ratio, bestPoint.ratio)) {
            best = score;
            bestPoint = solved;
        }
        if (fanSetpoint && !stopTested) {
            stopTested = true;
            // If stopping fails, still try the current-load flow before restoring rated flow.
            return AirflowPoint{0., *fanSetpoint, false};
        }
        // After a feasible dry fan point, accept OFF or another dry fan point.
        // Reducing flow alone is no reason to start the compressor.
        const bool startsCompressor = stopTested && solved.on && !fanSetpoint;
        if (alternative && score.acceptFirst() && !startsCompressor) {
            // The old effective setpoint was selected for another airflow.
            // If this point is already dry, try a warmer setpoint once at
            // exactly the same speed, without reheat or new physical limits.
            if (requestedT && solved.on && score.unnecessarilyCold()) {
                if (best.feasible() && best.overcoolingK + Score::temperatureBandK < score.overcoolingK) {
                    restoring = true;
                    return bestPoint;
                }
                warmRetried = true;
                best = score;
                bestPoint = solved;
                return AirflowPoint{solved.ratio, *requestedT, true};
            }
            return std::nullopt;
        }
        if (!pending.empty()) {
            proposal.ratio = pending.front();
            pending.erase(pending.begin());
            return proposal;
        }
        restoring = true;
        if (std::abs(bestPoint.ratio - solved.ratio) < 1e-6 && bestPoint.on == solved.on)
            return std::nullopt;
        return bestPoint;
    }
};

} // namespace aircon::operating_point
