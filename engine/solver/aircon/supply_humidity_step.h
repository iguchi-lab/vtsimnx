#pragma once

#include "aircon/aircon_tolerances.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>

namespace aircon {

// 除湿中の吹出湿度 x を、コイル計算が返す値へ外側反復で合わせるときの歩幅。
// 同じ温度・風量・処理領域の直前の残差から傾きを見積もる割線法。残差が一定の割合でしか
// 縮まないときは、残差より大きく進む。進めた直後に処理領域が変わるか残差が増えたら、
// その時間段階では残差の幅までに抑える（濡れと乾きの境を越える往復を断つ）。
class SupplyHumidityStep {
public:
    // Check the unrelaxed coil defect at an unchanged operating point.
    // Never accelerate the first observation, an oscillation, or a fan change.
    bool contracting(double residual, double setpoint, double flow, std::string_view regime) const {
        return !fanChanged_ && !capped_ && regime == regime_ && samePoint(setpoint, flow) &&
            residual * residual_ > 0. && std::abs(residual) < std::abs(residual_);
    }

    void afterFanUpdate() { fanChanged_ = true; }
    // residual: コイル計算の吹出湿度 − x。direct: 履歴がないときに残差の幅だけ進む（湿度優先）。
    double relaxation(double x, double residual, double setpoint, double flow,
                      const std::string& regime, bool direct, bool firstWetRh95 = false) {
        const bool same = samePoint(setpoint, flow);
        const bool sameCandidate = same && regime == regime_;
        if (overRelaxed_ && (regime_ != regime || std::abs(residual) > std::abs(residual_))) capped_ = true;
        // At a fixed outlet temperature the wet RH95 target is independent
        // of the old supply humidity. Try it once, then resume regular steps.
        const bool first = firstWetRh95 && regime_.empty() && regime == "rh95";
        // At most one extra full step per timestep, between wet points
        // at the same setpoint, with a confirmed change in actual flow.
        const bool refresh = fanChanged_ && !refreshed_ && !capped_ && firstWetRh95 &&
            regime_ == "rh95" && regime == "rh95" &&
            std::abs(setpoint_ - setpoint) < tol::kHistorySetpointK &&
            std::abs(flow_ - flow) >= tol::kHistoryFlowM3s;
        if (refresh) refreshed_ = true;
        double step = (direct || first || refresh) ? 1.0 : 0.5;
        const double change = residual - residual_;
        if (sameCandidate && std::abs(change) > tol::kHumidityDf &&
            std::abs(residual) <= 1.25 * std::abs(residual_)) {
            const double secant = -(x - x_) / change;
            if (std::isfinite(secant) && secant > 0.0)
                step = std::clamp(secant, 0.1, capped_ ? 1.0 : kMaxStep);
        }
        step = safeguardCrossing(x, residual, step, same, regime);
        fanChanged_ = false;
        x_ = x;
        residual_ = residual;
        setpoint_ = setpoint;
        flow_ = flow;
        regime_ = regime;
        overRelaxed_ = step > 1.0;
        return step;
    }

private:
    // Dry mixing can send the next wet trial back below a point with
    // positive residual. Bisect on each attempted crossing.
    double safeguardCrossing(double x, double residual, double step, bool same,
                             std::string_view regime) {
        if (!same || fanChanged_) lowerX_ = 0.;
        else if (regime != regime_ && residual_ > 0. && residual < 0.) lowerX_ = x_;
        if (lowerX_ > 0. && residual < 0. && x > lowerX_ && x + step * residual <= lowerX_)
            return .5 * (lowerX_ - x) / residual;
        return step;
    }

    bool samePoint(double setpoint, double flow) const {
        return std::abs(setpoint_ - setpoint) < tol::kHistorySetpointK &&
            std::abs(flow_ - flow) < tol::kHistoryFlowM3s;
    }

    bool fanChanged_ = false;
    bool refreshed_ = false;
    static constexpr double kMaxStep = 5.0;
    double lowerX_ = 0.;
    double x_ = 0.0;
    double residual_ = 0.0;
    double setpoint_ = std::numeric_limits<double>::quiet_NaN();
    double flow_ = 0.0;
    std::string regime_;
    bool overRelaxed_ = false;
    bool capped_ = false;
};

} // namespace aircon
