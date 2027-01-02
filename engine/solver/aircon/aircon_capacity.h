#pragma once

#include "aircon/aircon_operation_mode.h"
#include "vtsim_solver.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>

namespace aircon::capacity {

// Positive sensible duty [W] in the requested direction. The caller supplies
// the process flow magnitude in standard-air equivalent m³/s.
double sensibleCapacityW(OperationMode mode, double inlet, double outlet, double equivalent);

// Catalogue kW to W for minimum, rated and maximum duty. A missing
// or invalid field cannot set an active bound or a fan denominator.
inline double catalogueWatts(std::optional<double> kw) {
    const double watts = kw.value_or(0.) * 1000.;
    return watts > 0. && std::isfinite(watts) ? watts : 0.;
}

// Fan projection uses sensible demand; the equipment ceiling is total W.
// Keep these catalogue conversions identical for PT, PTX and outer control.
struct DuctRatings {
    double rated, minimum, maximum;

    bool validRange() const { return rated > minimum && minimum > 0.; }
};

DuctRatings ductRatings(const AirconSpec& spec, const std::string& mode);

inline bool roomUnit(const VertexProperties& ac) {
    return ac.model == "RAC" || ac.model == "CRIEPI";
}

// Restore the user's target only when the humidistat does not own it.
inline void restoreSetpointControl(VertexProperties& unit) {
    unit.aircon_control_state = AirconControlState::SetpointControlled;
    if (!unit.aircon_step.humidity_overcool_hold)
        unit.current_pre_temp = unit.current_requested_pre_temp;
}

// Direct equipment controls the same room from which it draws air.
// Eligibility of the pressure and moisture equations is checked separately.
inline bool directRoomUnit(const VertexProperties& ac) {
    return ac.in_node == ac.set_node && roomUnit(ac);
}

inline bool directRoomTemperatureControl(const VertexProperties& ac) {
    return directRoomUnit(ac) && ac.control_mode == AirconControlMode::TemperaturePriority;
}

// Compare total duty in W against the physical rating. Equality is feasible.
// Search tolerances belong to capacityBand, never to this decision.
inline AirconControlState runningState(double demand, double upper) {
    return demand > upper ? AirconControlState::CapacityLimited
                          : AirconControlState::SetpointControlled;
}

// The lower bound always uses directional sensible demand, even when
// the upper bound is set by a wet coil's total duty.
inline bool hasSensibleDemand(double sensibleW, double deadbandW) {
    return sensibleW > deadbandW;
}

// Active set of the bounded duty MCP. At the setpoint, test the
// lower bound on sensible demand and the upper bound on full coil
// duty. On the upper row the multiplier is the unmet temperature
// in the requested direction. Equality releases the bound.
inline AirconControlState dutyState(double sensibleW, double deadbandW,
                                    double totalW, double upperW,
                                    std::optional<double> limitedUnmetK = {}) {
    using State = AirconControlState;
    // Release the upper row before testing demand at the restored setpoint.
    if (limitedUnmetK && !(*limitedUnmetK > 0.)) return State::SetpointControlled;
    if (!hasSensibleDemand(sensibleW, deadbandW)) return State::Off;
    return limitedUnmetK ? State::CapacityLimited : runningState(totalW, upperW);
}

// Keep the feasible endpoint of a monotone constraint. In cooling the
// feasible temperature can be higher than the rejected one. A zero width
// tolerance preserves the fixed iteration budget of the duty projection.
template<class Feasible>
double bisectFeasibleBoundary(double accepted, double rejected, Feasible&& feasible,
                              int iterations, double widthTolerance) {
    for (int i = 0; i < iterations; ++i) {
        if (widthTolerance > 0. && std::abs(rejected - accepted) <= widthTolerance) break;
        const double mid = (accepted + rejected) * .5;
        if (feasible(mid)) accepted = mid;
        else rejected = mid;
    }
    return accepted;
}

// Scalar MCP for a monotone coil response: project the requested
// duty onto [0, feasible maximum]. The caller supplies the full coil
// and outlet constraints, in the same coordinates as the heat row.
// Zero returns control to the existing stop/duration policy.
template<class Feasible>
double projectDuty(double request, double upper, Feasible feasible, double deadbandW = 0.) {
    if (!std::isfinite(request) || !(upper > 0.)) return 0.;
    const auto state = dutyState(request, deadbandW, request, upper);
    if (state == AirconControlState::Off) return 0.;
    const double hi = state == AirconControlState::CapacityLimited ? upper : request;
    if (feasible(hi)) return hi;
    return bisectFeasibleBoundary(0., hi, feasible, 35, 0.);
}

bool unsafeCoolingTrial(double set, double supply, double neutral);

// The scalar response holds the other boundaries fixed. Never use it to
// coordinate several running units, even if only one first hits its limit.
inline bool heatingResponseEnabled(std::size_t runningUnits) {
    return runningUnits == 1;
}

// The full physical acceptance interval has the former one-sided width
// (1 W + 0.1% of rating). A symmetric search around an interior target
// therefore uses half that width on each side.
constexpr double kCapacityConvergenceRelTol = 0.0005;
constexpr double kCapacityConvergenceAbsTol = 0.5;  // [W]

inline double capacityToleranceW(double maxQ) {
    return std::min(std::abs(maxQ), std::abs(maxQ) * kCapacityConvergenceRelTol + kCapacityConvergenceAbsTol);
}

// Keep the complete numerical acceptance band inside a physical rating.
inline double boundedSearchTargetW(double rating) {
    return std::max(0., std::max(rating/2.,
        (rating-kCapacityConvergenceAbsTol)/(1.+kCapacityConvergenceRelTol)));
}

// Keep the controller residual allowance unchanged. The solved row has
// a much tighter 10 uW residual limit; a 0.5 mW interior target leaves
// 50 times that numerical margin without biasing cumulative heating load.
constexpr double kCapacityMaxResidualW = 1e-3;
inline double coupledCapacityTargetW(double rating) {
    return std::max(0., rating - .5*kCapacityMaxResidualW);
}

// Allow only a solver-residual-sized error (at most 1 mW), not the
// watt-scale search band above the equipment rating.
inline double capacityResidualToleranceW(double rating) {
    return std::max(1e-8, std::min(kCapacityMaxResidualW, 1e-6*std::abs(rating)));
}

inline bool physicalCapacityExceedsLimit(double currentQ, double rating) {
    return std::isfinite(currentQ) && std::isfinite(rating) &&
        currentQ > rating + capacityResidualToleranceW(rating);
}

// Position relative to the numerical search band, not the equipment rating.
// The upper edge retains the same solver residual allowance as the final audit.
enum class CapacityBand { Invalid, Spare, Within, Exceeded };

inline CapacityBand capacityBand(double currentQ, double maxQ) {
    if (!std::isfinite(currentQ) || !std::isfinite(maxQ)) return CapacityBand::Invalid;
    const double tol = capacityToleranceW(maxQ);
    if (physicalCapacityExceedsLimit(currentQ, maxQ + tol)) return CapacityBand::Exceeded;
    return currentQ < maxQ - tol ? CapacityBand::Spare : CapacityBand::Within;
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
                                             std::string* source = nullptr);

// A single solved operating point for both sides of the bracket. The
// controller owns the node and bracket history. True requests a new solve.
struct CapacityAdjustment {
    const std::string& airconKey;
    VertexProperties& nodeProps;
    OperationMode operationMode;
    double indoorTemp;
    double airFlowRate;
    double maxHeatCapacity;
    double currentTotal;
    CapacityBracketMap& capacityLimitBracket;
    std::ostringstream& oss;

    bool exceeded(std::optional<double> responseTrial = std::nullopt);
    bool spare();

private:
    bool advanceCapacityBracket(CapacityBracket& bracket, bool underCapacityPath,
                                std::optional<double> responseTrial = std::nullopt);
    bool verifyCapacityEndpoint(CapacityBracket& bracket, const char* separator);
};

} // namespace aircon::capacity
