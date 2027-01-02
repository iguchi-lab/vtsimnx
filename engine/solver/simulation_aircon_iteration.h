#pragma once

#include "simulation_context.h"
#include "simulation_metrics.h"
#include "types/aircon_control_state.h"
#include "vtsim_solver.h"
#include "vtsimnx_solver_timing.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace simulation {

// 同一時刻内の反復上限。計測用の通算回数は風量候補の切替時にもリセットしない。
struct AirconIterationBudget {
    const std::size_t maxControl;
    const std::size_t maxBoundary;
    const std::size_t maxCandidates;
    std::size_t control = 0;
    std::size_t boundary = 0;
    std::size_t candidates = 0;

    bool startNextCandidate() {
        if (++candidates > maxCandidates) return false;
        control = boundary = 0;
        return true;
    }

    // 吹出湿度の反復だけ別枠で数える。false は湿度境界の上限到達。
    bool count(AirconRecomputeReason action, bool& refreshDuctLimit) {
        if (action == AirconRecomputeReason::SupplyHumidityChanged) {
            if (boundary >= maxBoundary / 2) refreshDuctLimit = false;
            return ++boundary < maxBoundary;
        }
        refreshDuctLimit = false;
        boundary = 0;
        ++control;
        return true;
    }
};

// 配列順が同時変更時の優先順位。主因だけを計数し、全変更をマスクに残す。
struct AirconIterationRule {
    AirconRecomputeReason reason;
    const char* label;
    std::size_t TimestepSolveMetrics::*counter;
};

inline constexpr AirconIterationRule airconRules[] = {
    {AirconRecomputeReason::OnOffChanged, "onoff", &TimestepSolveMetrics::airconOnOffRecalc},
    {AirconRecomputeReason::CapacitySetpointChanged, "capacity", &TimestepSolveMetrics::airconCapacityRecalc},
    {AirconRecomputeReason::AirflowChanged, "flow", &TimestepSolveMetrics::airconFlowAdjustRecalc},
    {AirconRecomputeReason::SupplyHumidityChanged, "humidity", &TimestepSolveMetrics::airconSupplyHumidityRecalc},
};

inline const char* airconPassName(AirconRecomputeReason action) {
    for (const auto& rule : airconRules)
        if (rule.reason == action) return rule.label;
    return action == AirconRecomputeReason::None ? "accepted" : "unknown";
}

inline AirconRecomputeReason decideAirconIterationAction(AirconRecomputeReason reasons,
                                                         TimestepSolveMetrics* metrics = nullptr) {
    if (metrics) metrics->airconRecomputeReasonsMask |= static_cast<std::uint32_t>(reasons);
    for (const auto& rule : airconRules) {
        if (!hasReason(reasons, rule.reason)) continue;
        if (metrics) ++(metrics->*rule.counter);
        return rule.reason;
    }
    return AirconRecomputeReason::None;
}

namespace test_hooks {

// 統合テスト用。設定時は本番の空調分岐をバイパスする。
using AirconIterationOverride = std::optional<AirconRecomputeReason> (*)(AirconIterationContext&);
inline AirconIterationOverride& airconIterationOverride() {
    static AirconIterationOverride fn = nullptr;
    return fn;
}

struct ScopedAirconIterationOverride {
    AirconIterationOverride previous;
    explicit ScopedAirconIterationOverride(AirconIterationOverride fn)
        : previous(airconIterationOverride()) {
        airconIterationOverride() = fn;
    }
    ~ScopedAirconIterationOverride() { airconIterationOverride() = previous; }
    ScopedAirconIterationOverride(const ScopedAirconIterationOverride&) = delete;
    ScopedAirconIterationOverride& operator=(const ScopedAirconIterationOverride&) = delete;
};

} // namespace test_hooks

AirconRecomputeReason runAirconIteration(AirconIterationContext& ctx,
                                         const FlowRateMap& flowRates);

} // namespace simulation
