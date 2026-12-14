#pragma once

#include "../../vtsim_solver.h"
#include "core/ventilation/flow_calculation.h"
#include <cmath>

// =============================================================================
// FlowJacobian - 風量計算のヤコビアン（d(flow)/d(dp)）の共通関数群
// =============================================================================
//
// dp は「(source_total_pressure - target_total_pressure)」を想定。
// 返すのは dQ/d(dp)（= dQ/dp_source、dQ/dp_target は符号で分配する）。

namespace FlowJacobian {
inline double calcSimpleOpeningJacobian(double dp, const EdgeProperties& edgeData) {
    using namespace ventilation::flow_curve;
    return squareRootDerivative(PressureHead(dp), openingCoefficient(edgeData));
}

inline double calcGapJacobian(double dp, const EdgeProperties& edgeData) {
    using namespace ventilation::flow_curve;
    const PressureHead head(dp);
    const GapCurve gap(edgeData);
    return head.usePowerLaw() ? gap.powerLaw(head).derivative : gap.linearSlope();
}

inline double calcPressureLossJacobian(double dp, const EdgeProperties& edgeData) {
    using namespace ventilation::flow_curve;
    const auto coefficient = pressureLossCoefficient(edgeData);
    return coefficient ? squareRootDerivative(PressureHead(dp), *coefficient) : 0.0;
}
} // namespace FlowJacobian

namespace FanJacobian {
inline double calcFanJacobian(double dp, const EdgeProperties& edgeData) {
    using ventilation::flow_curve::FanCurve;
    if (!(ventilation::flow_curve::fanSmoothingWidthPa() > 0.0)) return 0.0;
    const auto curve = FanCurve::at<true>(dp, edgeData);
    // Fan pressure is -dp. Convert the derivative back to the branch sign.
    const double derivative = -(
        curve.middleWeightSlope * curve.middleFlow + curve.middleWeight * curve.middleSlope +
        curve.lowPressureWeightSlope * curve.lowPressureFlow
        + curve.lowPressureWeight * curve.lowPressureSlope +
        curve.freeFlowWeightSlope * edgeData.q_max);
    return std::isfinite(derivative) ? derivative : 0.0;
}
} // namespace FanJacobian

namespace FlowJacobianCommon {
// 統一されたヤコビアン計算関数（dQ/d(dp)、Q は体積流量 [m³/s]）
inline double calculateJacobian(double dp, const EdgeProperties& edgeData,
                                FlowCalculation::FlowLaw law) {
    using FlowCalculation::FlowLaw;
    switch (law) {
        case FlowLaw::Disabled:
        case FlowLaw::FixedVolume:
        case FlowLaw::Unknown: return 0.0;
        case FlowLaw::SimpleOpening: return FlowJacobian::calcSimpleOpeningJacobian(dp, edgeData);
        case FlowLaw::Gap: return FlowJacobian::calcGapJacobian(dp, edgeData);
        case FlowLaw::Fan: return FanJacobian::calcFanJacobian(dp, edgeData);
        case FlowLaw::PressureLoss: return FlowJacobian::calcPressureLossJacobian(dp, edgeData);
    }
    return 0.0;
}

inline double calculateJacobian(double dp, const EdgeProperties& edgeData,
                                FlowCalculation::FlowLaw law, double coefficientDensity) {
    using FlowCalculation::FlowLaw;
    using namespace ventilation::flow_curve;
    if (law == FlowLaw::SimpleOpening) {
        return squareRootDerivative(PressureHead(dp), openingCoefficient(edgeData, coefficientDensity));
    }
    if (law == FlowLaw::PressureLoss) {
        const auto coefficient = pressureLossCoefficient(edgeData, coefficientDensity);
        return coefficient ? squareRootDerivative(PressureHead(dp), *coefficient) : 0.0;
    }
    return calculateJacobian(dp, edgeData, law);
}

inline double calculateJacobian(double dp, const EdgeProperties& edgeData) {
    return calculateJacobian(dp, edgeData, FlowCalculation::resolveFlowLaw(edgeData));
}
} // namespace FlowJacobianCommon


