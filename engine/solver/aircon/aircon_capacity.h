#pragma once

#include "aircon/aircon_operation_mode.h"
#include "vtsim_solver.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string_view>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>

namespace aircon::capacity {

// The scalar response holds the other boundaries fixed. Never use it to
// coordinate several running units, even if only one first hits its limit.
inline bool heatingResponseEnabled(const char* flag, std::size_t runningUnits) {
    return runningUnits == 1 && (!flag || std::string_view(flag) == "1");
}

constexpr double kCapacityConvergenceRelTol = 0.001;
constexpr double kCapacityConvergenceAbsTol = 1.0;  // [W]

inline double capacityToleranceW(double target) {
    return std::min(std::abs(target),
                    std::abs(target) * kCapacityConvergenceRelTol + kCapacityConvergenceAbsTol);
}

// Place the existing numerical search band entirely below the physical rating.
// The half-rating case also covers equipment rated below the absolute tolerance.
inline double boundedSearchTargetW(double rating) {
    return std::max(0.0, std::max(rating / 2.0,
        (rating - kCapacityConvergenceAbsTol) / (1.0 + kCapacityConvergenceRelTol)));
}

inline bool physicalCapacityExceedsLimit(double currentQ, double rating) {
    return std::isfinite(currentQ) && std::isfinite(rating) &&
           currentQ > rating + 64.0 * std::numeric_limits<double>::epsilon() *
               std::max(1.0, std::abs(rating));
}

inline bool capacityExceedsLimit(double currentQ, double maxQ) {
    return std::isfinite(currentQ) && std::isfinite(maxQ) &&
           currentQ > maxQ + capacityToleranceW(maxQ);
}

inline bool capacityWellBelowLimit(double currentQ, double maxQ) {
    return std::isfinite(currentQ) && std::isfinite(maxQ) &&
           currentQ < maxQ - capacityToleranceW(maxQ);
}

/** 能力制限の設定温度探索 bracket。 */
struct CapacityBracket {
    double tLow = 0.0;
    double tHigh = 0.0;
    /** bracket 幅収束後、採用端点での熱計算をあと1回だけ待つ。 */
    bool finalVerificationPending = false;
    // Humidistats use safeguarded interpolation; legacy searches keep bisection.
    bool interpolate = false;
    double residualLow = std::numeric_limits<double>::quiet_NaN();
    double residualHigh = std::numeric_limits<double>::quiet_NaN();
    bool responsePending = false; // at most one local secant after a matrix trial
};

using CapacityBracketMap = std::unordered_map<std::string, CapacityBracket>;

std::optional<double> resolveMaxHeatCapacity(const VertexProperties& nodeProps,
                                             OperationMode operationMode,
                                             std::string& source);

void applyExceededCapacityAdjustment(
    const std::string& airconKey,
    VertexProperties& nodeProps,
    OperationMode operationMode,
    double indoorTemp,
    double airFlowRate,
    double maxHeatCapacity,
    double currentTotal,
    CapacityBracketMap& capacityLimitBracket,
    std::ostringstream& oss,
    bool& adjustmentMade,
    std::optional<double> responseTrial = std::nullopt);

void applyUnderCapacityBracketAdjustment(
    const std::string& airconKey,
    VertexProperties& nodeProps,
    OperationMode operationMode,
    double indoorTemp,
    double airFlowRate,
    double maxHeatCapacity,
    double currentTotal,
    CapacityBracketMap& capacityLimitBracket,
    std::ostringstream& oss,
    bool& adjustmentMade);

} // namespace aircon::capacity
