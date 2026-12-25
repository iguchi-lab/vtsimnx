#pragma once
#include "simulation_aircon_profile.h"
#include "simulation_coupling_profile.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <nlohmann/json.hpp>

namespace simulation {

// Keep reports bounded even in long annual runs. The last event is saved
// separately so an error at the end of a truncated run remains diagnosable.
struct TimestepDiagnostics {
    static constexpr std::size_t eventLimit = 128;
    std::size_t count = 0;
    nlohmann::json events = nlohmann::json::array();
    nlohmann::json last;

    void record(nlohmann::json event) {
        ++count;
        if (events.size() < eventLimit) events.push_back(event);
        last = std::move(event);
    }

    void appendTimestep(const TimestepDiagnostics& step, std::size_t timestep) {
        if (step.count == 0) return;
        count += step.count;
        for (const auto& event : step.events) {
            if (events.size() == eventLimit) break;
            auto stamped = event;
            stamped["timestep"] = timestep;
            events.push_back(std::move(stamped));
        }
        last = step.last;
        last["timestep"] = timestep;
    }

    nlohmann::json toJson() const {
        return {{"event_count", count}, {"omitted_event_count", count - events.size()},
                {"events", events}, {"last_event", last}};
    }
};

using PressureDiagnostics = TimestepDiagnostics;

// Only completed steps with a dual-setpoint AUTO stop trial are aggregated.
// A reused trial contributes to the accepted step counters, but not to separate
// main-trial work. Subtract reusedPressureSolves from trialPressureSolves when
// adding discarded trial calls to the ordinary accepted pressure counter.
struct AutoStopTrialProfile {
    std::size_t steps = 0, reusedSteps = 0, trialIterations = 0, mainIterations = 0;
    std::size_t reusedIterations = 0, trialPressureSolves = 0, reusedPressureSolves = 0;
    double trialMs = 0.0, mainMs = 0.0;

    void recordTrial(std::size_t iterations, std::size_t pressureSolves, double ms, bool reused) {
        steps = 1;
        trialIterations = iterations;
        trialPressureSolves = pressureSolves;
        trialMs = ms;
        if (reused) {
            reusedSteps = 1;
            reusedIterations = iterations;
            reusedPressureSolves = pressureSolves;
        }
    }

    void recordMainAttempt(std::size_t iterations) {
        if (steps) mainIterations += iterations;
    }

    void merge(const AutoStopTrialProfile& other) {
        steps += other.steps;
        reusedSteps += other.reusedSteps;
        reusedIterations += other.reusedIterations;
        trialPressureSolves += other.trialPressureSolves;
        reusedPressureSolves += other.reusedPressureSolves;
        trialIterations += other.trialIterations;
        mainIterations += other.mainIterations;
        trialMs += other.trialMs;
        mainMs += other.mainMs;
    }

    nlohmann::json toJson() const {
        return {{"steps", steps}, {"reused_steps", reusedSteps}, {"trial_ms", trialMs},
                {"reused_coupled_iterations", reusedIterations},
                {"trial_pressure_solve_calls", trialPressureSolves},
                {"reused_pressure_solve_calls", reusedPressureSolves},
                {"trial_coupled_iterations", trialIterations}, {"main_ms", mainMs},
                {"main_coupled_iterations", mainIterations}};
    }
};

// タイムステップ単位の連成・ソルバ計測。
struct TimestepSolveMetrics {
    std::optional<AirconProfile> airconProfile;
    std::optional<CouplingProfile> couplingProfile;
    std::size_t outerIterations = 0;
    std::size_t outerIterationsMax = 0;      // 1タイムステップあたりの最大外側反復
    std::size_t solveTimesteps = 0;          // 連成を回したタイムステップ数（run 集約用）
    std::size_t outerIterationsGe3 = 0;      // outerIterations >= 3 のタイムステップ数
    std::size_t coupledIterations = 0; // 内側連成の累積回数（外側をまたぐ）
    std::size_t pressureSolveCalls = 0;
    std::size_t pressureCeresCalls = 0;
    std::size_t pressureCeresRefinement = 0;
    std::size_t pressureCeresAfterNewton = 0;
    std::size_t pressureCeresOther = 0;
    std::size_t pressureCeresIterations = 0;
    std::size_t pressureFallbackCount = 0;
    std::size_t pressureNewtonAccepted = 0;    // 自前 Newton で受理した圧力計算の回数
    std::size_t pressureNewtonToCeres = 0;     // Newton を試して Ceres に回った回数
    std::size_t pressureNewtonIterations = 0;
    std::size_t pressureWindContinuationAttempts = 0;
    std::size_t pressureWindContinuationAccepted = 0;
    PressureDiagnostics pressureDiagnostics;
    TimestepDiagnostics timestepRetryDiagnostics;
    nlohmann::json roomCondensation; // sparse accepted drain events, one-based steps
    nlohmann::json surfaceCondensation;
    nlohmann::json surfaceFrostUnmodeled;
    std::size_t roomCondensationCorrections = 0;
    std::size_t offOutletRetryAccepted = 0;
    std::size_t offOutletRetryRejected = 0;
    std::size_t thermalRhsOnlyBuilds = 0;
    std::size_t thermalFullBuilds = 0;
    std::size_t humidityPatternAnalyzes = 0;
    std::size_t humidityFactorizes = 0;
    std::size_t humidityRhsOnlySolves = 0;
    std::size_t humiditySolutionReuse = 0;
    std::size_t airconFlowAdjustRecalc = 0;
    std::size_t airconOnOffRecalc = 0;
    std::size_t airconCapacityRecalc = 0;
    std::size_t airconSupplyHumidityRecalc = 0;
    // AirconRecomputeReason の OR（タイムステップ内の外側反復をまたぐ）
    std::uint32_t airconRecomputeReasonsMask = 0;
    // These flags describe the first outer pass only. Count only completed steps.
    bool autoNewton = false, autoAttempted = false, autoSolved = false;
    std::size_t autoSteps = 0, autoSelected = 0, autoTrials = 0, autoAccepted = 0;
    double pressureMs = 0.0;
    double thermalMs = 0.0;
    double humidityMs = 0.0;
    double airconMs = 0.0;
    AutoStopTrialProfile stopTrial;

    const char* autoRejection = nullptr;
    nlohmann::json autoBreakdown;

    void recordAutoStep(const char* state, const char* outcome) {
        auto& counter = autoBreakdown[state][outcome];
        if (counter.is_null()) counter = std::size_t{0};
        ++counter.get_ref<nlohmann::json::number_unsigned_t&>();
    }

    void reset() { *this = TimestepSolveMetrics{}; }

    /** タイムステップ終了時に outer 分布用フィールドを確定する。 */
    void finalizeTimestepOuterStats() {
        ++solveTimesteps;
        if (outerIterations > outerIterationsMax) {
            outerIterationsMax = outerIterations;
        }
        if (outerIterations >= 3) {
            ++outerIterationsGe3;
        }
    }

    std::size_t airconRecalcTotal() const {
        return airconFlowAdjustRecalc + airconOnOffRecalc + airconCapacityRecalc +
               airconSupplyHumidityRecalc;
    }

    nlohmann::json toJson() const {
        const auto recalcTotal = airconRecalcTotal();
        nlohmann::json j{
            {"outer_iterations", outerIterations},
            {"outer_iterations_max", outerIterationsMax},
            {"solve_timesteps", solveTimesteps},
            {"outer_iterations_ge3", outerIterationsGe3},
            {"coupled_iterations", coupledIterations},
            {"pressure_solve_calls", pressureSolveCalls},
            {"pressure_ceres_calls", pressureCeresCalls},
            {"pressure_ceres_refinement", pressureCeresRefinement},
            {"pressure_ceres_after_newton", pressureCeresAfterNewton},
            {"pressure_ceres_other", pressureCeresOther},
            {"pressure_ceres_iterations", pressureCeresIterations},
            {"pressure_fallback_count", pressureFallbackCount},
            {"pressure_newton_accepted", pressureNewtonAccepted},
            {"pressure_newton_to_ceres", pressureNewtonToCeres},
            {"pressure_newton_iterations", pressureNewtonIterations},
            {"pressure_wind_continuation_attempts", pressureWindContinuationAttempts},
            {"pressure_wind_continuation_accepted", pressureWindContinuationAccepted},
            {"thermal_rhs_only_builds", thermalRhsOnlyBuilds},
            {"thermal_full_builds", thermalFullBuilds},
            {"humidity_pattern_analyzes", humidityPatternAnalyzes},
            {"humidity_factorizes", humidityFactorizes},
            {"humidity_rhs_only_solves", humidityRhsOnlySolves},
            {"humidity_solution_reuse", humiditySolutionReuse},
            {"aircon_flow_adjust_recalc", airconFlowAdjustRecalc},
            {"aircon_on_off_recalc", airconOnOffRecalc},
            {"aircon_capacity_recalc", airconCapacityRecalc},
            {"aircon_supply_humidity_recalc", airconSupplyHumidityRecalc},
            {"aircon_recalc_total", recalcTotal},
            {"aircon_recompute_reasons_mask", airconRecomputeReasonsMask},
            {"pressure_ms", pressureMs},
            {"thermal_ms", thermalMs},
            {"humidity_ms", humidityMs},
            {"aircon_ms", airconMs},
            {"off_outlet_retry_accepted", offOutletRetryAccepted},
            {"off_outlet_retry_rejected", offOutletRetryRejected},
        };
        if (stopTrial.steps) j["auto_stop_trial"] = stopTrial.toJson();
        if (autoSteps) {
            j["auto_hvac"] = {{"steps", autoSteps}, {"sequential", autoSteps-autoSelected},
                              {"newton_selected", autoSelected}, {"newton_attempted", autoTrials},
                              {"newton_accepted", autoAccepted}, {"fallback", autoTrials-autoAccepted},
                              {"by_state", autoBreakdown}};
        }
        if (solveTimesteps > 0) {
            j["outer_iterations_mean"] =
                static_cast<double>(outerIterations) / static_cast<double>(solveTimesteps);
            j["outer_iterations_ge3_share"] =
                static_cast<double>(outerIterationsGe3) / static_cast<double>(solveTimesteps);
        }
        if (recalcTotal > 0) {
            j["aircon_capacity_recalc_share"] =
                static_cast<double>(airconCapacityRecalc) / static_cast<double>(recalcTotal);
        }
        if (couplingProfile) j["coupling_profile"] = couplingProfile->json();
        if (!roomCondensation.is_null()) {
            j["room_condensation"] = roomCondensation;
            j["surface_condensation"] = surfaceCondensation;
            j["surface_frost_unmodeled"] = surfaceFrostUnmodeled;
            j["room_condensation_corrections"] = roomCondensationCorrections;
        }
        if (airconProfile) j["aircon_profile"] = airconProfile->json();
        return j;
    }
};

// meta に outerIter / coupledIter を必ず付ける。
inline std::string appendLoopMeta(std::string_view base,
                                  int outerIter1Based,
                                  std::optional<int> coupledIter1Based = std::nullopt) {
    std::string out(base);
    if (!out.empty()) out.push_back(',');
    out += "outerIter=";
    out += std::to_string(outerIter1Based);
    if (coupledIter1Based.has_value()) {
        out += ",coupledIter=";
        out += std::to_string(*coupledIter1Based);
    }
    return out;
}

} // namespace simulation
