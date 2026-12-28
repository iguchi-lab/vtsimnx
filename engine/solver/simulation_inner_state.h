#pragma once

#include "aircon/aircon_airflow.h"
#include "core/humidity/humidity_solver.h"
#include "core/coupled_solver.h"
#include "simulation_runner_helpers.h"
#include "simulation_timestep_state.h"

#include <cstddef>
#include <functional>
#include <limits>

namespace simulation::detail {

// One instance per runInnerCoupling. A fan retry discards only history that
// describes convergence at the previous airflow, not the trial or its budget.
struct InnerCouplingState {
    struct AirflowHistory {
        double prevRawTemperatureChange = std::numeric_limits<double>::infinity();
        CouplingChangePredictor changePredictor;
        TemperatureOscillation oscillation;
        LargeTemperatureOscillation largeOscillation;
        aircon::airflow::HeatingOutletDrift outletDrift;
        bool previousReverseLoad = false;

        // Sample only the final pair. Replacing the airflow history also
        // invalidates the previous boundary's load.
        bool sustainedReverseLoad(std::size_t iteration, std::size_t limit,
                                  const std::function<bool()>& reverse) {
            if (!reverse) return false;
            if (iteration == limit) return previousReverseLoad && reverse();
            previousReverseLoad = iteration + 1 == limit && reverse();
            return false;
        }

        bool humidityPending = false;
        bool dampMoistureCycle = false;
        bool reuseTransportState = false;
    } history;

    CouplingSnapshot snap;
    core::humidity::HumiditySolveStats lastHumiditySolveStats{};
    double lastLatentAppliedW = 0.0;
    std::size_t coupledIter = 0;
    aircon::airflow::HeatSpeedTrial heatSpeed;
    bool refinePressure = false;
    double passTemperatureAlpha = 1.0;
    enum class NewtonTrial { Idle, WaitingForAirflow, Ready };
    NewtonTrial newton = NewtonTrial::Idle;

    bool takeNewtonTrial() {
        if (newton != NewtonTrial::Ready) return false;
        newton = NewtonTrial::Idle;
        return true;
    }
    void airflowSettled() {
        if (newton == NewtonTrial::WaitingForAirflow) newton = NewtonTrial::Ready;
    }
    bool solveDuct = false;

    // A new boundary can reuse the selected solver, never its old solution.
    // Keep sequential recovery after rejection or pressure refinement.
    bool canRetryNewton(bool solved) const { return solved && !refinePressure; }

    // Only an exact moist trial may skip transport during a mandatory
    // repeat. Automatic PT can reuse the downstream water solve's decision.
    void scheduleNextTrial(coupled_solver::TrialMode mode, bool solved, bool exactRepeat) {
        if (!canRetryNewton(solved)) return;
        if (mode.moist() && exactRepeat) history.reuseTransportState = true;
        else if (mode.moist() || (mode.automatic() && !history.reuseTransportState))
            newton = NewtonTrial::Ready;
    }

    void resetForAirflowRetry(bool solved) {
        history = {};
        if (canRetryNewton(solved)) newton = NewtonTrial::Ready;
    }
};

} // namespace simulation::detail
