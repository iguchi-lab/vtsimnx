#pragma once

#include <algorithm>
#include <cmath>
#include <optional>

namespace aircon::airflow {

// 外側反復でファン速度比 s を、負荷から決まる要求速度比 g(s) に合わせる（s = g(s)）。
// 直前の2点から傾きを見積もる割線法。1点目と、残差が減らなかったときは中点へ進む。
// 1 時間段階・1 機器の探索で、時間段階の先頭で作り直す。
class FanSpeedFixedPoint {
public:
    double next(double speed, double requested, bool minimumProcess, bool frozenFirst = false) {
        const double residual = requested - speed;
        if (!previous_ && frozenFirst) {
            previous_ = Point{speed, requested, minimumProcess};
            return std::clamp(requested, 0.0, 1.0);
        }
        double step = kDamping;
        // The minimum-flow law is continuous at its floor. A sign change
        // brackets the root even if the floor diagnostic toggles. Interpolate
        // inside that bracket rather than repeatedly crossing it by damping.
        if (previous_ && residual * (previous_->requested - previous_->speed) < 0.0 &&
            std::abs(speed - previous_->speed) > kMinSpeedChange) {
            const double oldResidual = previous_->requested - previous_->speed;
            const double root = speed - residual * (speed - previous_->speed) /
                (residual - oldResidual);
            previous_ = Point{speed, requested, minimumProcess};
            return std::clamp(root, 0.0, 1.0);
        }
        if (previous_ && previous_->minimumProcess == minimumProcess &&
            std::abs(residual) < std::abs(previous_->requested - previous_->speed) &&
            std::abs(speed - previous_->speed) > kMinSpeedChange) {
            const double slope = (requested - previous_->requested) / (speed - previous_->speed);
            step = 1.0 / (1.0 - std::min(slope, kMaxSlope));
        }
        previous_ = Point{speed, requested, minimumProcess};
        // A secant extrapolation can otherwise erase the flow while both
        // samples still demand positive ventilation. Keep the trial inside
        // a positive neighborhood; an actual zero request remains allowed.
        const double lower = std::clamp(0.5 * std::min(speed, requested), 0.0, 1.0);
        return std::clamp(speed + step * residual, lower, 1.0);
    }

private:
    struct Point { double speed; double requested; bool minimumProcess; };
    static constexpr double kDamping = 0.5;
    static constexpr double kMaxSlope = 0.8;          // 歩幅は残差の 5 倍まで
    static constexpr double kMinSpeedChange = 1e-6;
    std::optional<Point> previous_;
};

} // namespace aircon::airflow
