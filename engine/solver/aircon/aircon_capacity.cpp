#include "aircon/aircon_capacity.h"

#include "archenv/include/archenv.h"
#include "simulation_error.h"
#include "simulation_runner_helpers.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace {
constexpr double kAirDensity = archenv::DENSITY_DRY_AIR;         // [kg/m^3]
constexpr double kAirSpecificHeat = archenv::SPECIFIC_HEAT_AIR;   // [J/(kg·K)]
constexpr int kSetpointSearchMaxIterations = 32;
constexpr double kSetpointSearchTolerance = 1e-3;                 // [degC]
constexpr double kSetpointFloor = 0.0;
constexpr double kSetpointCeiling = 50.0;
constexpr double kCapacityLimitInitialBracketWidth = 10.0;        // [degC]
constexpr int kCapacityLimitMaxBracketExpansions = 8;

inline double clampHeatCapacity(double value) {
    if (!std::isfinite(value)) {
        return 0.0;
    }
    return value;
}

inline bool capacityNearMax(double currentQ, double maxQ) {
    return std::isfinite(currentQ) && std::isfinite(maxQ) &&
           !aircon::capacity::capacityExceedsLimit(currentQ, maxQ) &&
           !aircon::capacity::capacityWellBelowLimit(currentQ, maxQ);
}

/** 最終検証用: 探索帯上限を確認し、不足は成功扱い。 */
inline bool capacityNotExceeded(double currentQ, double maxQ) {
    return std::isfinite(currentQ) && std::isfinite(maxQ) &&
           !aircon::capacity::capacityExceedsLimit(currentQ, maxQ);
}

inline double estimateHeatCapacityForSetpoint(OperationMode operationMode,
                                              double inletTemp,
                                              double setpoint,
                                              double airFlowRate) {
    if (std::abs(airFlowRate) <= std::numeric_limits<double>::epsilon()) {
        return 0.0;
    }
    double deltaT = 0.0;
    if (isHeating(operationMode)) {
        deltaT = std::max(0.0, setpoint - inletTemp);
    } else {
        deltaT = std::max(0.0, inletTemp - setpoint);
    }
    return clampHeatCapacity(kAirDensity * kAirSpecificHeat * std::abs(airFlowRate) * deltaT);
}

inline std::optional<double> findCapacityLimitedSetpoint(OperationMode operationMode,
                                                         double inletTemp,
                                                         double currentSetpoint,
                                                         double airFlowRate,
                                                         double maxHeatCapacity) {
    if (!std::isfinite(inletTemp) || !std::isfinite(currentSetpoint) || !std::isfinite(maxHeatCapacity)) {
        return std::nullopt;
    }

    if (isHeating(operationMode)) {
        double feasible = std::min(inletTemp, currentSetpoint);
        double infeasible = std::max(inletTemp, currentSetpoint);
        if (estimateHeatCapacityForSetpoint(operationMode, inletTemp, infeasible, airFlowRate) <= maxHeatCapacity) {
            return std::nullopt;
        }
        for (int i = 0; i < kSetpointSearchMaxIterations && (infeasible - feasible) > kSetpointSearchTolerance; ++i) {
            const double mid = 0.5 * (feasible + infeasible);
            if (estimateHeatCapacityForSetpoint(operationMode, inletTemp, mid, airFlowRate) <= maxHeatCapacity) {
                feasible = mid;
            } else {
                infeasible = mid;
            }
        }
        return feasible;
    }

    double infeasible = std::min(inletTemp, currentSetpoint);
    double feasible = std::max(inletTemp, currentSetpoint);
    if (estimateHeatCapacityForSetpoint(operationMode, inletTemp, infeasible, airFlowRate) <= maxHeatCapacity) {
        return std::nullopt;
    }
    for (int i = 0; i < kSetpointSearchMaxIterations && (feasible - infeasible) > kSetpointSearchTolerance; ++i) {
        const double mid = 0.5 * (feasible + infeasible);
        if (estimateHeatCapacityForSetpoint(operationMode, inletTemp, mid, airFlowRate) <= maxHeatCapacity) {
            feasible = mid;
        } else {
            infeasible = mid;
        }
    }
    return feasible;
}

struct CapacityLimitBracketResult {
    double newSetpoint = 0.0;
    bool bracketConverged = false;
    bool capacityConverged = false;
};

inline double feasibleEndpoint(bool heating, double tLow, double tHigh) {
    return heating ? tLow : tHigh;
}

void initCapacityLimitBracket(bool heating,
                              double currentPreTemp,
                              double inletTemp,
                              double airFlowRate,
                              double maxHeatCapacity,
                              aircon::capacity::CapacityBracket& bracket) {
    double width = kCapacityLimitInitialBracketWidth;
    for (int expand = 0; expand <= kCapacityLimitMaxBracketExpansions; ++expand) {
        if (heating) {
            bracket.tLow = std::max(kSetpointFloor, currentPreTemp - width);
            bracket.tHigh = currentPreTemp;
            const double qFeasible =
                estimateHeatCapacityForSetpoint(OperationMode::Heating, inletTemp, bracket.tLow, airFlowRate);
            if (qFeasible <= maxHeatCapacity || bracket.tLow <= kSetpointFloor + 1e-12) {
                break;
            }
        } else {
            bracket.tLow = currentPreTemp;
            bracket.tHigh = std::min(kSetpointCeiling, currentPreTemp + width);
            const double qFeasible =
                estimateHeatCapacityForSetpoint(OperationMode::Cooling, inletTemp, bracket.tHigh, airFlowRate);
            if (qFeasible <= maxHeatCapacity || bracket.tHigh >= kSetpointCeiling - 1e-12) {
                break;
            }
        }
        width *= 2.0;
    }
    bracket.finalVerificationPending = false;
    bracket.residualLow = bracket.residualHigh = std::numeric_limits<double>::quiet_NaN();
}

bool tryExpandCapacityBracket(bool heating,
                              double inletTemp,
                              double airFlowRate,
                              double maxHeatCapacity,
                              aircon::capacity::CapacityBracket& bracket) {
    const double prevWidth = std::max(0.0, bracket.tHigh - bracket.tLow);
    double width = std::max(kCapacityLimitInitialBracketWidth, prevWidth * 2.0);
    const double anchor = heating ? bracket.tHigh : bracket.tLow;  // 超過側の端
    bool expanded = false;
    for (int expand = 0; expand <= kCapacityLimitMaxBracketExpansions; ++expand) {
        const double oldLow = bracket.tLow;
        const double oldHigh = bracket.tHigh;
        if (heating) {
            bracket.tHigh = anchor;
            bracket.tLow = std::max(kSetpointFloor, anchor - width);
            const double qFeasible =
                estimateHeatCapacityForSetpoint(OperationMode::Heating, inletTemp, bracket.tLow, airFlowRate);
            expanded = (bracket.tLow < oldLow - 1e-12);
            if (qFeasible <= maxHeatCapacity || bracket.tLow <= kSetpointFloor + 1e-12) {
                break;
            }
        } else {
            bracket.tLow = anchor;
            bracket.tHigh = std::min(kSetpointCeiling, anchor + width);
            const double qFeasible =
                estimateHeatCapacityForSetpoint(OperationMode::Cooling, inletTemp, bracket.tHigh, airFlowRate);
            expanded = (bracket.tHigh > oldHigh + 1e-12);
            if (qFeasible <= maxHeatCapacity || bracket.tHigh >= kSetpointCeiling - 1e-12) {
                break;
            }
        }
        if (!expanded) {
            break;
        }
        width *= 2.0;
    }
    bracket.finalVerificationPending = false;
    bracket.residualLow = bracket.residualHigh = std::numeric_limits<double>::quiet_NaN();
    return expanded || (bracket.tHigh - bracket.tLow) > prevWidth + 1e-12;
}

CapacityLimitBracketResult stepCapacityLimitBracket(bool heating, double maxQ, double currentQ,
                                                    double currentSetpoint,
                                                    aircon::capacity::CapacityBracket& bracket,
                                                    bool racEnthalpy) {
    auto& tLow = bracket.tLow;
    auto& tHigh = bracket.tHigh;
    // 現在点の処理熱量で先に収束判定する。
    if (capacityNearMax(currentQ, maxQ)) {
        return {currentSetpoint, /*bracketConverged=*/false, /*capacityConverged=*/true};
    }

    if (currentQ > maxQ) {
        if (heating) {
            tHigh = currentSetpoint;
            bracket.residualHigh = currentQ-maxQ;
        } else {
            tLow = currentSetpoint;
            bracket.residualLow = currentQ-maxQ;
        }
    } else {
        if (heating) {
            tLow = currentSetpoint;
            bracket.residualLow = currentQ-maxQ;
        } else {
            tHigh = currentSetpoint;
            bracket.residualHigh = currentQ-maxQ;
        }
    }

    if (tHigh < tLow) {
        std::swap(tLow, tHigh);
        std::swap(bracket.residualLow, bracket.residualHigh);
    }

    // At short timesteps C/dt and dehumidification can make 0.001 K
    // span several watts. With a measured sign change let the watt test
    // above decide. Keep a finite stop for discontinuities and stale bounds.
    const bool straddles = std::isfinite(bracket.residualLow) &&
                           std::isfinite(bracket.residualHigh) &&
                           bracket.residualLow * bracket.residualHigh < 0.0;
    const double widthLimit = racEnthalpy && straddles ? 1e-6 : kSetpointSearchTolerance;
    const bool bracketConverged = (tHigh - tLow) <= widthLimit;
    if (bracketConverged) {
        // 幅だけ収束したら「能力を超えない側」の端点を最終候補にする
        return {feasibleEndpoint(heating, tLow, tHigh), true, false};
    }
    const bool afterResponse = std::exchange(bracket.responsePending, false);
    double newSetpoint = 0.5 * (tLow + tHigh);
    if (bracket.interpolate && straddles) {
        // The coil-derived limit also moves with the inlet state. Store
        // Q-Qmax at each measured point, not loads relative to today's limit.
        // Safeguarded interpolation uses only opposite-sign residuals,
        // and keep each trial strictly inside the bracket.
        const double fraction = -bracket.residualLow/(bracket.residualHigh-bracket.residualLow);
        // Near-endpoint interpolation can stagnate after a coupled load moves.
        // Use bisection there, instead of repeatedly clipping to the same side.
        const double candidate = tLow + fraction*(tHigh-tLow);
        // A matrix trial is often very near the root. Allow one local
        // secant inside the bracket before restoring the usual 10% guard.
        if ((fraction >= 0.1 && fraction <= 0.9) ||
            (afterResponse && candidate > tLow + kSetpointSearchTolerance &&
             candidate < tHigh - kSetpointSearchTolerance))
            newSetpoint = candidate;
    }
    return {newSetpoint, false, false};
}

aircon::capacity::CapacityBracket& ensureCapacityLimitBracket(
    aircon::capacity::CapacityBracketMap& brackets,
    const std::string& airconKey,
    bool heating,
    double currentPreTemp,
    double inletTemp,
    double airFlowRate,
    double maxHeatCapacity) {
    auto it = brackets.find(airconKey);
    if (it == brackets.end()) {
        aircon::capacity::CapacityBracket bracket;
        initCapacityLimitBracket(heating, currentPreTemp, inletTemp, airFlowRate, maxHeatCapacity, bracket);
        brackets[airconKey] = bracket;
        it = brackets.find(airconKey);
    }
    return it->second;
}

void applyBracketStepResult(
    const std::string& airconKey,
    VertexProperties& nodeProps,
    bool heating,
    double maxHeatCapacity,
    double currentTotal,
    double previousSetpoint,
    double indoorTemp,
    double airFlowRate,
    aircon::capacity::CapacityBracketMap& capacityLimitBracket,
    aircon::capacity::CapacityBracket& bracket,
    const CapacityLimitBracketResult& result,
    std::ostringstream& oss,
    bool& adjustmentMade,
    bool underCapacityPath) {
    nodeProps.aircon_control_state = AirconControlState::CapacityLimited;

    // 最終検証待ちの再計算結果を評価する
    if (bracket.finalVerificationPending) {
        if (capacityNotExceeded(currentTotal, maxHeatCapacity)) {
            capacityLimitBracket.erase(airconKey);
            nodeProps.current_pre_temp = previousSetpoint;
            oss << (underCapacityPath ? ", " : " → ");
            oss << "bracket最終検証OK 設定温度=" << previousSetpoint
                << "°C（処理熱量=" << currentTotal << "W）";
            return;
        }
        // まだ超過: 可能なら bracket を広げて探索再開。広げられなければ打ち切り。
        if (tryExpandCapacityBracket(heating, indoorTemp, airFlowRate, maxHeatCapacity, bracket)) {
            const double mid = 0.5 * (bracket.tLow + bracket.tHigh);
            nodeProps.current_pre_temp = mid;
            adjustmentMade = true;
            oss << (underCapacityPath ? ", " : " → ");
            oss << "最終検証でも超過のため bracket 拡張 設定温度="
                << previousSetpoint << "→" << mid << "°C, 再計算要求";
            return;
        }
        capacityLimitBracket.erase(airconKey);
        nodeProps.current_pre_temp = previousSetpoint;
        oss << (underCapacityPath ? ", " : " → ");
        oss << "bracket最終検証でも能力超過のまま探索終了 設定温度=" << previousSetpoint
            << "°C（処理熱量=" << currentTotal << "W, 上限=" << maxHeatCapacity << "W）";
        throw simulation::Error(
            simulation::ErrorCode::CapacityConstraintUnresolved,
            "Aircon capacity constraint unresolved: aircon=" + airconKey +
                ", Q=" + std::to_string(currentTotal) + "W, Qmax=" + std::to_string(maxHeatCapacity) +
                "W, setpoint=" + std::to_string(previousSetpoint) + "C");
    }

    nodeProps.current_pre_temp = result.newSetpoint;
    const bool setpointChanged =
        std::abs(result.newSetpoint - previousSetpoint) > kSetpointSearchTolerance;
    if (setpointChanged) {
        adjustmentMade = true;
    }

    if (result.capacityConverged) {
        capacityLimitBracket.erase(airconKey);
        oss << (underCapacityPath ? ", " : " → ");
        oss << "二分探索収束 設定温度=" << result.newSetpoint << "°C（処理熱量≒最大能力）";
        if (setpointChanged) {
            oss << ", 再計算要求";
        }
        return;
    }

    if (result.bracketConverged) {
        // 幅収束: 能力非超過側端点を採用し、熱計算の最終確認をちょうど1回だけ要求する
        bracket.finalVerificationPending = true;
        adjustmentMade = true;
        oss << (underCapacityPath ? ", " : " → ");
        oss << "設定温度補正=" << previousSetpoint << "→" << result.newSetpoint
            << "°C（bracket幅収束・最終検証のため再計算1回）";
        return;
    }

    adjustmentMade = true;
    oss << (underCapacityPath ? ", " : " → ");
    if (underCapacityPath) {
        oss << "設定温度補正=" << previousSetpoint << "→" << result.newSetpoint << "°C, 再計算要求";
    } else {
        oss << "超過, 設定温度補正=" << previousSetpoint << "→" << result.newSetpoint
            << "°C（能力=" << maxHeatCapacity << "W）, 再計算要求";
    }
}

} // namespace

namespace aircon::capacity {

bool unsafeCoolingTrial(double set, double supply, double neutral) {
    if (!(neutral > set && supply < set)) return false;
    // For a direct return the first bracket starts at the room setpoint.
    // At fixed flows T_supply varies linearly from supply to neutral.
    const double trial = 0.5 * (set + std::min(kSetpointCeiling, set + kCapacityLimitInitialBracketWidth));
    if (trial <= neutral) return false;
    const double predicted = supply + (trial - set) * (neutral - supply) / (neutral - set);
    return simulation::detail::couplingTemperatureUnphysical(predicted);
}

std::optional<double> resolveMaxHeatCapacity(const VertexProperties& nodeProps,
                                             OperationMode operationMode,
                                             std::string& source) {
    const std::string mode = modeKey(operationMode);
    if (const auto* spec = nodeProps.getAirconSpec()) {
        // 優先順: max → rtd → mid
        // DUCT_CENTRAL では rtd が定格（最大級）で mid より大きいことが多い。
        // mid を上限にすると定格未満で設定温度を下げ続け、外側ループが増える。
        auto maxV = spec->getCapacity(mode, "max");
        if (maxV && *maxV > 0) {
            source = "Q." + mode + ".max";
            return *maxV * 1000.0;
        }
        auto rtdV = spec->getCapacity(mode, "rtd");
        if (rtdV && *rtdV > 0) {
            source = "Q." + mode + ".rtd";
            return *rtdV * 1000.0;
        }
        auto midV = spec->getCapacity(mode, "mid");
        if (midV && *midV > 0) {
            source = "Q." + mode + ".mid";
            return *midV * 1000.0;
        }
    }
    return std::nullopt;
}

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
    std::optional<double> responseTrial) {
    if (!std::isfinite(indoorTemp) || !std::isfinite(currentTotal) || !std::isfinite(maxHeatCapacity)) {
        oss << " → 非有限な処理熱量/温度のため設定補正をスキップ";
        return;
    }
    // A remote controlled-room setpoint is not the coil outlet temperature.
    // Its inlet/setpoint estimate can be zero despite a real positive load.
    const bool remoteSetpoint = !nodeProps.set_node.empty() &&
        nodeProps.set_node != nodeProps.key && nodeProps.set_node != nodeProps.in_node;
    auto limitedSetpoint = remoteSetpoint ? std::optional<double>{} : findCapacityLimitedSetpoint(
        operationMode,
        indoorTemp,
        nodeProps.current_pre_temp,
        airFlowRate,
        maxHeatCapacity);
    const double previousSetpoint = nodeProps.current_pre_temp;
    if (limitedSetpoint) {
        // 公式経路へ入る前に未完了の bracket を捨てる
        capacityLimitBracket.erase(airconKey);
        nodeProps.current_pre_temp = *limitedSetpoint;
        nodeProps.aircon_control_state = AirconControlState::CapacityLimited;
        adjustmentMade = true;
        oss << " → 超過, 設定温度補正=" << previousSetpoint << "→" << *limitedSetpoint << "°C";
        oss << ", 再計算要求";
        return;
    }

    const bool heating = isHeating(operationMode);
    auto& bracket = ensureCapacityLimitBracket(
        capacityLimitBracket, airconKey, heating, nodeProps.current_pre_temp,
        indoorTemp, airFlowRate, maxHeatCapacity);

    if (bracket.finalVerificationPending) {
        applyBracketStepResult(airconKey, nodeProps, heating, maxHeatCapacity, currentTotal,
                               previousSetpoint, indoorTemp, airFlowRate, capacityLimitBracket,
                               bracket, CapacityLimitBracketResult{}, oss, adjustmentMade,
                               /*underCapacityPath=*/false);
        return;
    }

    auto result = stepCapacityLimitBracket(heating, maxHeatCapacity, currentTotal,
                                                 nodeProps.current_pre_temp, bracket,
                                                 nodeProps.aircon_step.rac_enthalpy_load);
    if (heating && responseTrial && !result.bracketConverged && !result.capacityConverged &&
        *responseTrial > bracket.tLow + kSetpointSearchTolerance &&
        *responseTrial < bracket.tHigh - kSetpointSearchTolerance) {
        result.newSetpoint = *responseTrial;
        bracket.interpolate = true;
        bracket.responsePending = true;
        oss << " 熱行列で上限温度を推定";
    }
    applyBracketStepResult(airconKey, nodeProps, heating, maxHeatCapacity, currentTotal,
                           previousSetpoint, indoorTemp, airFlowRate, capacityLimitBracket,
                           bracket, result, oss, adjustmentMade, /*underCapacityPath=*/false);
}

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
    bool& adjustmentMade) {
    const double previousSetpoint = nodeProps.current_pre_temp;
    oss << " → 不足（能力=" << maxHeatCapacity << "Wに合わせて探索継続）";
    const bool heating = isHeating(operationMode);
    // under 経路では既存 bracket 前提。無い場合は何もしない（呼び出し側で count チェック済み）
    auto it = capacityLimitBracket.find(airconKey);
    if (it == capacityLimitBracket.end()) {
        return;
    }
    auto& bracket = it->second;

    if (bracket.finalVerificationPending) {
        applyBracketStepResult(airconKey, nodeProps, heating, maxHeatCapacity, currentTotal,
                               previousSetpoint, indoorTemp, airFlowRate, capacityLimitBracket,
                               bracket, CapacityLimitBracketResult{}, oss, adjustmentMade,
                               /*underCapacityPath=*/true);
        return;
    }

    const auto result = stepCapacityLimitBracket(heating, maxHeatCapacity, currentTotal,
                                                 nodeProps.current_pre_temp, bracket,
                                                 nodeProps.aircon_step.rac_enthalpy_load);
    applyBracketStepResult(airconKey, nodeProps, heating, maxHeatCapacity, currentTotal,
                           previousSetpoint, indoorTemp, airFlowRate, capacityLimitBracket,
                           bracket, result, oss, adjustmentMade, /*underCapacityPath=*/true);
}

} // namespace aircon::capacity
