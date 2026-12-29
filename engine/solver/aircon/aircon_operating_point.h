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
    double temperatureExcess = 0.0;
    double humidityExcess = 0.0;
    std::optional<double> powerW = std::nullopt;
    bool feasible() const { return temperatureExcess <= 0.1 && humidityExcess <= 0.1; }
    bool acceptFirst() const { return feasible() && !powerW; }
};

// The requested cooling temperature is an upper constraint. Within that
// envelope, reduce RH shortfall. Only simultaneous control ranks feasible points by power. Never reward RH that
// fell only because an underpowered candidate let the room overheat.
inline bool better(const Score& a, const Score& b) {
    if (a.feasible() != b.feasible()) return a.feasible();
    if (a.feasible()) return a.powerW < b.powerW;
    const double at = std::max(0.0, a.temperatureExcess - 0.1);
    const double bt = std::max(0.0, b.temperatureExcess - 0.1);
    if (std::abs(at - bt) > 0.01) return at < bt;
    const double ah = std::max(0.0, a.humidityExcess - 0.1);
    const double bh = std::max(0.0, b.humidityExcess - 0.1);
    if (std::abs(ah - bh) > 0.01) return ah < bh;
    return false;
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

    bool prefer(const Score& score, double speed) const {
        if (score.powerW && score.feasible() && best.feasible() && score.powerW == best.powerW)
            return speed < bestPoint.ratio;
        return better(score, best);
    }

    std::optional<AirflowPoint> nextPoint(Score score, const AirflowPoint& solved,
                                           AirflowPoint proposal, bool alternative,
                                           std::optional<double> fanSetpoint = std::nullopt) {
        if (fanSetpoint || prefer(score, solved.ratio)) {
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
        if (alternative && score.acceptFirst() && !startsCompressor) return std::nullopt;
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
