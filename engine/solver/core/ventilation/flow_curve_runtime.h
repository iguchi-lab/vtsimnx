#pragma once

#include "../../types/common_types.h"
#include "../../archenv/include/archenv.h"

namespace ventilation::flow_curve {

inline constexpr double kDefaultPressureLinearLimitPa = archenv::TOLERANCE_SMALL;
inline constexpr double kDefaultFanSmoothingWidthPa = archenv::TOLERANCE_MEDIUM;

struct RuntimeTuning {
    double pressureLinearLimitPa = kDefaultPressureLinearLimitPa;
    double fanSmoothingWidthPa = kDefaultFanSmoothingWidthPa;
    // simulation.ventilation_balance="mass" / ventilation_opening_density（#155）
    bool massBalance = false;
    bool moistDensity = false;
    bool openingDensityUpwind = true;
};

inline RuntimeTuning& runtimeTuning() {
    static RuntimeTuning tuning;
    return tuning;
}

inline void resetRuntimeTuningToDefaults() {
    runtimeTuning() = RuntimeTuning{};
}

inline double effectivePressureLinearLimitPa(const SimulationConstants& constants) noexcept {
    return (constants.pressureFlowLinearLimitPa > 0.0)
               ? constants.pressureFlowLinearLimitPa
               : kDefaultPressureLinearLimitPa;
}

inline double effectiveFanSmoothingWidthPa(const SimulationConstants& constants) noexcept {
    return (constants.fanCurveSmoothingWidthPa > 0.0) ? constants.fanCurveSmoothingWidthPa
                                                       : kDefaultFanSmoothingWidthPa;
}

inline void applySimulationTuning(const SimulationConstants& constants) {
    auto& tuning = runtimeTuning();
    tuning.pressureLinearLimitPa = effectivePressureLinearLimitPa(constants);
    tuning.fanSmoothingWidthPa = effectiveFanSmoothingWidthPa(constants);
    tuning.massBalance = constants.ventilationMassBalance;
    tuning.moistDensity = constants.ventilationMoistDensity;
    tuning.openingDensityUpwind = !constants.ventilationOpeningDensityRho0;
}

inline double pressureLinearLimitPa() noexcept {
    return runtimeTuning().pressureLinearLimitPa;
}

inline double fanSmoothingWidthPa() noexcept {
    return runtimeTuning().fanSmoothingWidthPa;
}

inline bool massBalance() noexcept {
    return runtimeTuning().massBalance;
}

} // namespace ventilation::flow_curve