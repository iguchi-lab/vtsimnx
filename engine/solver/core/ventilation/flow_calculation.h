#pragma once

#include "../../vtsim_solver.h"
#include "../../archenv/include/archenv.h"
#include "flow_law.h"
#include "flow_curve.h"
#include <cmath>

// A branch has one flow law. Compute Q and dQ/d(dp) together for pressure
// and coupled Newton assembly; residual-only callers need only Q.
namespace FlowCalculation {

template<bool WithDerivative>
inline ventilation::flow_curve::FlowLinearization evaluateFan(
    double dp, const ventilation::flow_curve::FanPoints& edge) {
    using namespace ventilation::flow_curve;
    const auto curve = FanCurve::at<WithDerivative>(dp, edge);
    const double flow = curve.shutoffWeight * 0.0 +
        curve.middleWeight * curve.middleFlow +
        curve.lowPressureWeight * curve.lowPressureFlow +
        curve.freeFlowWeight * edge.q_max;
    // Fan pressure is -dp: change the sign of the pressure derivative.
    double derivative = 0.0;
    if constexpr (WithDerivative) {
        if (fanSmoothingWidthPa() > 0.0) {
            derivative = -(curve.middleWeightSlope * curve.middleFlow
                + curve.middleWeight * curve.middleSlope
                + curve.lowPressureWeightSlope * curve.lowPressureFlow
                + curve.lowPressureWeight * curve.lowPressureSlope
                + curve.freeFlowWeightSlope * edge.q_max);
            if (!std::isfinite(derivative)) derivative = 0.0;
        }
    }
    return {flow, derivative};
}

template<bool WithDerivative>
inline ventilation::flow_curve::FlowLinearization evaluateFlow(
    double dp, const EdgeProperties& edge, FlowLaw law,
    double density = archenv::DENSITY_DRY_AIR) {
    using namespace ventilation::flow_curve;
    auto opening = [dp](double coefficient) {
        const PressureHead head(dp);
        return FlowLinearization{squareRootFlow(head, coefficient),
            WithDerivative ? squareRootDerivative(head, coefficient) : 0.0};
    };
    switch (law) {
        case FlowLaw::FixedVolume:
            return {edge.current_vol, 0.0};
        case FlowLaw::SimpleOpening:
            return opening(openingCoefficient(edge, density));
        case FlowLaw::Gap: {
            const PressureHead head(dp);
            const GapCurve gap(edge);
            if (head.usePowerLaw()) return gap.powerLaw(head);
            const double slope = gap.linearSlope();
            return {slope * dp, slope};
        }
        case FlowLaw::Fan:
            return evaluateFan<WithDerivative>(dp, FanPoints::current(edge));
        case FlowLaw::PressureLoss: {
            const auto coefficient = pressureLossCoefficient(edge, density);
            return coefficient ? opening(*coefficient) : FlowLinearization{};
        }
        case FlowLaw::Disabled:
        case FlowLaw::Unknown:
            return {};
    }
    return {};
}

inline double calculateUnifiedFlow(double dp, const EdgeProperties& edge, FlowLaw law,
                                   double density = archenv::DENSITY_DRY_AIR) {
    return evaluateFlow<false>(dp, edge, law, density).flow;
}

// Public/mutable-edge callers classify the current state on every call.
inline double calculateUnifiedFlow(double dp, const EdgeProperties& edge) {
    return calculateUnifiedFlow(dp, edge, resolveFlowLaw(edge));
}

} // namespace FlowCalculation
