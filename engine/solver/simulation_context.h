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
    aircon::airflow::HeatingFanSpeedSearch* fanSearch = nullptr;
    bool startedOff = false;
    bool refreshDuctLimit = false;
    bool holdFanSpeed = false;
    // Only an actual provisional switch may discard the initial thermal trial.
    std::function<bool()> tryEarlyStop{};
    // Issued only by a changed, already accepted condensation trial; consumed
    // on the next inner solve even if the candidate is rejected.
    bool retryMoistCondensation = false;
    // A new controller-prescribed fan or supply humidity boundary is a
    // different physical problem. Reopen the eligible wet duct PTX trial
    // once, but never on an unchanged final-state rejection.
    bool retryMoistDuctBoundary = false;

    void refineCondensationFlow() {
        if (!constants.pressureCalc || !constants.moistEnthalpyEnabled) return;
        // At x=0.01, 1.2 kg/m3 * 5e-9 m3/s * x is 0.216 mg/h.
        // This sets the flow scale only. Each film still has to pass its own residual check.
        constants.ventilationTolerance = std::min(constants.ventilationTolerance, 5e-9);
        retryMoistCondensation = true;
    }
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
    return InnerCouplingContext{
        ctx.ventilation,
        ctx.thermal,
        ctx.humidity,
        ctx.constants,
        ctx.logs,
        ctx.timings,
        ctx.meta,
        ctx.metrics,
    };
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
