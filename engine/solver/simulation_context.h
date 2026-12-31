#pragma once

#include "aircon/heating_fan_speed_search.h"
#include "simulation_metrics.h"
#include "vtsim_solver.h"
#include "vtsimnx_solver_timing.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <optional>
#include <ostream>
#include <string_view>

class VentilationNetwork;
class ThermalNetwork;
namespace aircon::airflow { class DuctOperatingPoint; }
class HumidityNetwork;
class ContaminantNetwork;
class AirconController;

namespace simulation {

// One automatic selection per timestep. A new boundary can reuse the
// selection, but a discarded timestep must not repeat a failed trial.
struct AutomaticTrial {
    enum class State { Disabled, Ready, Accepted, Rejected, SequentialRetry };
    State state = State::Disabled;
    const char* rejection = nullptr;

    bool enabled() const { return state != State::Disabled && state != State::SequentialRetry; }
    bool attempted() const { return state != State::Disabled && state != State::Ready; }
    bool accepted() const { return state == State::Accepted; }
    void record(bool solved, const char* reason = nullptr) {
        if (state != State::Ready) return;
        state = solved ? State::Accepted : State::Rejected;
        rejection = solved ? nullptr : reason;
    }
    const char* outcome() const {
        if (!attempted()) return "not_attempted";
        if (accepted()) return "accepted";
        return rejection ? rejection : "unknown_rejection";
    }
    void retryStep() {
        if (!attempted()) return;
        state = State::SequentialRetry;
        if (!rejection) rejection = "timestep_retry";
    }
};

// 非所有参照の束ね。公開 runSimulation シグネチャは維持し、内部で組み立てる。
struct Context {
    VentilationNetwork& ventilation;
    ThermalNetwork& thermal;
    HumidityNetwork& humidity;
    ContaminantNetwork& contaminant;
    AirconController& aircon;
    const SimulationConstants& constants;
    std::ostream& logs;
    TimingList& timings;
    std::string_view meta;
    TimestepSolveMetrics* metrics = nullptr;
    long simulationTimestepIndex = 0;
    AutomaticTrial automatic{};
};

struct InnerCouplingContext {
    VentilationNetwork& ventilation;
    ThermalNetwork& thermal;
    HumidityNetwork& humidity;
    // Local to this timestep attempt. Never carry a tighter solve into the next step.
    SimulationConstants constants;
    std::ostream& logs;
    TimingList& timings;
    std::string_view meta;
    TimestepSolveMetrics* metrics = nullptr;
    AutomaticTrial* automatic = nullptr;
    aircon::airflow::HeatingFanSpeedSearch* fanSearch = nullptr;
    bool startedOff = false;
    bool refreshDuctLimit = false;
    bool holdFanSpeed = false;
    bool outerFanOnly = false;
    // Installed only for a single, unconstrained AUTO duct boundary.
    std::function<bool()> reverseLoad{};
    // A changed physical boundary reopens PTX once. Rechecking an
    // unchanged rejected state does not.
    std::string_view changedBoundary{};
    long simulationTimestepIndex = 0; // validation trace, including warmup

    void refineMoistureBoundary(double temperatureLimitK, bool refineFlow);
    void refineCondensation();
};

struct AirconIterationContext {
    AirconController& aircon;
    ThermalNetwork& thermal;
    VentilationNetwork& ventilation;
    const SimulationConstants& constants;
    std::ostream& logs;
    TimingList& timings;
    std::string_view meta;
    TimestepSolveMetrics* metrics = nullptr;
    aircon::airflow::HeatingFanSpeedSearch* fanSearch = nullptr;
    std::optional<double> heatingRestartBandK = std::nullopt;
    long simulationTimestepIndex = 0;
    bool ductCapacityLimited = false;
    aircon::airflow::DuctOperatingPoint* ductPoint = nullptr;
};

inline int toLogIndex1Based(std::size_t zeroBased) noexcept {
    if (zeroBased >= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        return std::numeric_limits<int>::max();
    }
    return static_cast<int>(zeroBased + 1);
}

inline InnerCouplingContext makeInnerCouplingContext(Context& ctx) {
    auto inner = InnerCouplingContext{
        ctx.ventilation,
        ctx.thermal,
        ctx.humidity,
        ctx.constants,
        ctx.logs,
        ctx.timings,
        ctx.meta,
        ctx.metrics,
        &ctx.automatic,
    };
    inner.simulationTimestepIndex = ctx.simulationTimestepIndex;
    return inner;
}

inline AirconIterationContext makeAirconIterationContext(Context& ctx, std::string_view meta) {
    return AirconIterationContext{
        ctx.aircon,
        ctx.thermal,
        ctx.ventilation,
        ctx.constants,
        ctx.logs,
        ctx.timings,
        meta,
        ctx.metrics,
        nullptr,
        std::nullopt,
        ctx.simulationTimestepIndex,
    };
}

} // namespace simulation
