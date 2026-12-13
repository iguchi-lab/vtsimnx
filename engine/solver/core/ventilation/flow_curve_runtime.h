#pragma once

#include "../../types/common_types.h"
#include "../../archenv/include/archenv.h"

namespace ventilation::flow_curve {

inline constexpr double kDefaultPressureLinearLimitPa = archenv::TOLERANCE_SMALL;
inline constexpr double kDefaultFanSmoothingWidthPa = archenv::TOLERANCE_MEDIUM;

struct RuntimeTuning {
    double pressureLinearLimitPa = kDefaultPressureLinearLimitPa;
    double fanSmoothingWidthPa = kDefaultFanSmoothingWidthPa;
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
}

inline double pressureLinearLimitPa() noexcept {
    return runtimeTuning().pressureLinearLimitPa;
}

inline double fanSmoothingWidthPa() noexcept {
    return runtimeTuning().fanSmoothingWidthPa;
}

} // namespace ventilation::flow_curve