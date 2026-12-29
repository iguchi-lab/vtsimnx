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
    bool feasible() const { return temperatureExcess <= 0.1 && humidityExcess <= 0.1; }
};

// The requested cooling temperature is an upper constraint. Within that
// envelope, reduce RH shortfall. Equivalent points retain the first solution;
// electricity is an output, not a control objective. Never reward RH that
// fell only because an underpowered candidate let the room overheat.
inline bool better(const Score& a, const Score& b) {
    if (a.feasible() != b.feasible()) return a.feasible();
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
    bool seededFromPrevious = false;
    bool initialized = false;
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

    bool started() const { return initialized || seededFromPrevious; }

    void enqueue(double value) {
        const double r = std::clamp(value, minimumRatio, 1.0);
        for (double old : tried) if (std::abs(r-old) < 1e-3) return;
        for (double old : pending) if (std::abs(r-old) < 1e-3) return;
        pending.push_back(r);
    }

    void rememberPoint(Score score, const AirflowPoint& solved) {
        // A command can resolve to OFF, even if it began with a nonzero ratio.
        if (!solved.on && solved.ratio != 0.) tried.push_back(0.);
        if (!std::isfinite(best.temperatureExcess) || better(score, best)) {
            best = score;
            bestPoint = solved;
        }
    }

    void expandIfNeeded() {
        if (!pending.empty() || expanded || best.feasible()) return;
        expanded = true;
        for (double fraction : {0., .25, .5, .75, 1.})
            enqueue(minimumRatio + fraction * (1. - minimumRatio));
    }

    // The demand point has priority. Only expand the bounded grid if none
    // of the physically solved points meets both room requirements.
    std::optional<AirflowPoint> nextPoint(Score score, const AirflowPoint& solved,
                                           AirflowPoint proposal, bool alternative,
                                           std::optional<double> stopSetpoint = std::nullopt) {
        rememberPoint(score, solved);
        if ((alternative || seededFromPrevious) && score.feasible()) return std::nullopt;
        expandIfNeeded();
        if (!pending.empty()) {
            proposal.ratio = pending.front();
            pending.erase(pending.begin());
            return proposal;
        }
        // Cooling can increase RH if it cannot remove enough moisture.
        // Compare OFF once when no running point met the requirements.
        // Its eligibility comes from the ordinary on/off duration policy.
        if (stopSetpoint && !best.feasible() &&
            std::find(tried.begin(), tried.end(), 0.) == tried.end())
            return AirflowPoint{0., *stopSetpoint, false, false};
        restoring = true;
        if (std::abs(bestPoint.ratio - solved.ratio) < 1e-6 && bestPoint.on == solved.on)
            return std::nullopt;
        return bestPoint;
    }
};

} // namespace aircon::operating_point
