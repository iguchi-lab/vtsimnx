#pragma once

#include "simulation_context.h"
#include "core/dry_coupling.h"
#include "simulation_coupled_step.h"
#include "simulation_timestep_state.h"
#include "vtsimnx_solver_timing.h"

#include <cstddef>
#include <stdexcept>
#include <optional>
#include <string>

namespace simulation {

// 0=Disabled, 1=廃止, 2=FromPhaseChange（材料相変化）
enum class LatentCouplingMode {
    Disabled = 0,
    FromPhaseChange = 2,
};

inline LatentCouplingMode latentCouplingModeFromConstants(const SimulationConstants& c) {
    switch (c.latentCouplingMode) {
    case static_cast<int>(LatentCouplingMode::FromPhaseChange):
        return LatentCouplingMode::FromPhaseChange;
    case 0:
        return LatentCouplingMode::Disabled;
    default:
        throw std::invalid_argument("latent_coupling_mode must be disabled (0) or from_phase_change (2)");
    }
}

inline bool latentCouplingActive(const SimulationConstants& c) {
    if (!(c.humidityCalc && c.temperatureCalc && c.moistureCouplingEnabled)) {
        return false;
    }
    return latentCouplingModeFromConstants(c) == LatentCouplingMode::FromPhaseChange;
}

// A failed physical candidate only identifies units for a possible numerical retry.
struct PtxNumericalRetry {
    beta_coupling::TrialRetryUnits units;
    std::string failure;
};

[[nodiscard]] std::optional<PtxNumericalRetry> runInnerCoupling(InnerCouplingContext& ctx,
                      bool logEnabled,
                      std::size_t outerIteration,
                      const detail::TimestepInitialState& initial,
                      CoupledStepData& step,
                      int& totalIterations,
                      detail::SeparatedHeatSources& heatSources,
                      bool forceMinTwoCouplingIters);

// moistureCouplingEnabled=false 時: 外側ループごとに1回だけ湿気を更新する。
void runDecoupledHumidityStep(InnerCouplingContext& ctx,
                              const detail::TimestepInitialState& initial,
                              CoupledStepData& step,
                              std::size_t outerIteration,
                              detail::SeparatedHeatSources* heatSources = nullptr);

} // namespace simulation
