#pragma once

#include "../../vtsim_solver.h"
#include "../../archenv/include/archenv.h"
#include "flow_curve_runtime.h"

#include <algorithm>
#include <cmath>
#include <optional>

namespace ventilation::flow_curve {

struct PressureHead {
    static constexpr double linearLimit = kDefaultPressureLinearLimitPa;
    double delta;
    double magnitude;

    explicit PressureHead(double dp) : delta(dp), magnitude(std::abs(dp)) {}
    bool usePowerLaw() const { return magnitude >= pressureLinearLimitPa(); }
    double sign() const { return delta >= 0.0 ? 1.0 : -1.0; }
};

inline double openingCoefficient(const EdgeProperties& edge) {
    return edge.alpha * edge.area * std::sqrt(2.0 / archenv::DENSITY_DRY_AIR);
}

// 質量収支（#155）で係数の密度を風上 ρ(T) にする版。
inline double openingCoefficient(const EdgeProperties& edge, double density) {
    return edge.alpha * edge.area * std::sqrt(2.0 / density);
}

inline std::optional<double> pressureLossCoefficient(const EdgeProperties& edge, double density) {
    double loss = edge.k_total;
    if (!(loss > 0.0) && edge.friction_factor > 0.0 &&
        edge.length >= 0.0 && edge.diameter > 0.0) {
        loss = edge.friction_factor * edge.length / edge.diameter + edge.zeta_total;
    }
    if (!(edge.area > 0.0) || !(loss > 0.0)) return std::nullopt;
    return edge.area * std::sqrt(2.0 / (density * loss));
}

inline std::optional<double> pressureLossCoefficient(const EdgeProperties& edge) {
    return pressureLossCoefficient(edge, archenv::DENSITY_DRY_AIR);
}

inline double squareRootFlow(const PressureHead& head, double coefficient) {
    if (head.usePowerLaw()) return head.sign() * coefficient * std::sqrt(head.magnitude);
    const double limit = pressureLinearLimitPa();
    return coefficient * std::sqrt(limit) * (head.delta / limit);
}

inline double squareRootDerivative(const PressureHead& head, double coefficient) {
    if (head.usePowerLaw()) return 0.5 * coefficient / std::sqrt(head.magnitude);
    const double limit = pressureLinearLimitPa();
    return coefficient * std::sqrt(limit) / limit;
}

// Invert both pieces of squareRootFlow, including its small-pressure linear region.
struct OpeningPressureDrop {
    double pressure;
    double derivative;
};

inline OpeningPressureDrop invertOpeningFlow(double flow, double coefficient) {
    const double normalizedFlow = flow / coefficient;
    const double linearLimit = std::sqrt(pressureLinearLimitPa());
    if (std::abs(normalizedFlow) < linearLimit) {
        return {normalizedFlow * linearLimit, linearLimit / coefficient};
    }
    return {normalizedFlow * std::abs(normalizedFlow), 2.0 * std::abs(normalizedFlow) / coefficient};
}

struct FlowLinearization {
    double flow;
    double derivative;
};

struct GapCurve {
    double coefficient;
    double exponent;

    explicit GapCurve(const EdgeProperties& edge)
        : coefficient(edge.a), exponent(1.0 / (edge.n == 0.0 ? 1.0 : edge.n)) {}

    double linearSlope() const {
        return coefficient * std::pow(pressureLinearLimitPa(), exponent - 1.0);
    }

    // |Q| = a|dp|^(1/n) gives d|Q|/d|dp| = (1/n)|Q|/|dp|, so one pow serves both.
    // Only valid where head.usePowerLaw(), i.e. |dp| >= limit > 0.
    FlowLinearization powerLaw(const PressureHead& head) const {
        const double magnitudeFlow = coefficient * std::pow(head.magnitude, exponent);
        return {head.sign() * magnitudeFlow, exponent * magnitudeFlow / head.magnitude};
    }
};

// The linear slope depends on the runtime linear limit as well as a and n, so
// build this per pressure problem rather than once per network.
struct GapLaw {
    GapCurve curve;
    double linearSlope;

    explicit GapLaw(const EdgeProperties& edge) : curve(edge), linearSlope(curve.linearSlope()) {}

    FlowLinearization evaluate(double dp) const {
        const PressureHead head(dp);
        if (head.usePowerLaw()) return curve.powerLaw(head);
        return {linearSlope * dp, linearSlope};
    }
};

// A trial changes only the two points of the fan curve. Keep schedules
// and topology on the original edge until a speed has been accepted.
struct FanPoints {
    double q_max, q1, p_max, p1;
    static constexpr double shutoffPa = 1e-6;

    static FanPoints current(const EdgeProperties& e) {
        return {e.q_max,e.q1,e.p_max,e.p1};
    }

    static FanPoints atSpeed(const EdgeProperties& e, double ratio) {
        const double s=std::clamp(ratio,0.,1.);
        if (!(s>0.)) return {0.,0.,shutoffPa,0.};
        const double p=std::max(shutoffPa,s*s*e.p_max_rated);
        return {s*e.q_max_rated,s*e.q1_rated,p,std::min(s*s*e.p1_rated,p)};
    }
};

struct FanCurve {
    static constexpr double width = kDefaultFanSmoothingWidthPa;

    double shutoffWeight;
    double middleWeight;
    double freeFlowWeight;
    double middleFlow;
    double lowPressureFlow;
    double middleSlope;
    double lowPressureSlope;

    // Value and derivatives use the same smoothing weights.
    template<bool ForDerivative>
    static FanCurve at(double dp, const FanPoints& edge,
                       double dPressure=1., double dMax=0., double dKnee=0.) {
        const double pressure = -dp;
        const double width = fanSmoothingWidthPa();
        auto weight = [pressure, width](double threshold) {
            const double delta = pressure - threshold;
            const double x = (1.0 / width) * delta;
            return std::tanh(x);
        };
        const double high = weight(edge.p_max + width);
        const double mid = weight(edge.p1 + width);
        const double low = weight(width);
        const double s1 = 0.5 * (high + 1.0);
        const double s2 = 0.5 * (mid + 1.0);
        const double s0 = 0.5 * (low + 1.0);
        const double span = edge.p1 - edge.p_max;
        const bool flatMiddle = edge.p1 == edge.p_max;
        const bool flatLow = edge.p1 == 0.0;

        FanCurve curve{
            s1, s2 * (1.0 - s1), 1.0 - s0,
            flatMiddle ? edge.q1 : edge.q1 * (pressure - edge.p_max) / span,
            flatLow ? edge.q_max
                    : edge.q1 + (edge.q_max - edge.q1) * (pressure - edge.p1) / (-edge.p1),
            0.0, 0.0,
            s0 * (1.0 - s2), 0.0, 0.0, 0.0,
        };
        if constexpr (ForDerivative) {
            auto slope = [width](double t) { return 0.5 * (1.0 - t * t) * (1.0 / width); };
            const double ds1 = slope(high)*(dPressure-dMax);
            const double ds2 = slope(mid)*(dPressure-dKnee);
            const double ds0 = slope(low)*dPressure;
            curve.middleSlope = flatMiddle ? 0.0 : edge.q1 / span;
            curve.lowPressureSlope = flatLow ? 0.0 : (edge.q_max - edge.q1) / (-edge.p1);
            curve.middleWeightSlope = ds2 * (1.0 - s1) + s2 * (-ds1);
            curve.lowPressureWeightSlope = ds0 * (1.0 - s2) + s0 * (-ds2);
            curve.freeFlowWeightSlope = -ds0;
        }
        return curve;
    }

    // q scales with speed, pressure breakpoints with speed squared.
    // The smoothing width is fixed in Pa. Differentiate the moving
    // breakpoints as well as the linear segments, at fixed pressure.
    static double speedSlope(double dp, const FanPoints& e, double speed) {
        // At rated speed choose the running (left) derivative.
        if (!(speed>0.) || speed>1.) return 0.;
        const double dm=e.p_max>FanPoints::shutoffPa ? 2.*e.p_max/speed : 0.;
        const double dk=e.p1<e.p_max ? 2.*e.p1/speed : dm;
        const auto c=at<true>(dp,e,0.,dm,dk);
        const double span=e.p1-e.p_max;
        const double middle=c.middleFlow/speed - (span==0. ? 0. :
            (e.q1*dm+c.middleFlow*(dk-dm))/span);
        const double low=c.lowPressureFlow/speed + (e.p1==0. ? 0. :
            (e.q_max-c.lowPressureFlow)*dk/e.p1);
        return c.middleWeightSlope*c.middleFlow + c.middleWeight*middle +
               c.lowPressureWeightSlope*c.lowPressureFlow + c.lowPressureWeight*low +
               c.freeFlowWeight*e.q_max/speed;
    }

    double lowPressureWeight;
    double middleWeightSlope;
    double lowPressureWeightSlope;
    double freeFlowWeightSlope;
};

} // namespace ventilation::flow_curve
