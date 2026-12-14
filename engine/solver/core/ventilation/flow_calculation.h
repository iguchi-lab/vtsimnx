#pragma once

#include "../../vtsim_solver.h"
#include "../../archenv/include/archenv.h"
#include "flow_law.h"
#include "flow_curve.h"
#include <cmath>

// =============================================================================
// FlowCalculation - 風量計算の共通関数群（double専用）
// =============================================================================

namespace FlowCalculation {

inline double calcSimpleOpeningFlow(double dp, const EdgeProperties& edgeData) {
    using namespace ventilation::flow_curve;
    return squareRootFlow(PressureHead(dp), openingCoefficient(edgeData));
}

inline double calcGapFlow(double dp, const EdgeProperties& edgeData) {
    using namespace ventilation::flow_curve;
    const PressureHead head(dp);
    const GapCurve gap(edgeData);
    if (head.usePowerLaw()) {
        return head.sign() * gap.coefficient * std::pow(head.magnitude, gap.exponent);
    }
    return gap.linearSlope() * dp;
}

inline double calcPressureLossFlow(double dp, const EdgeProperties& edgeData) {
    using namespace ventilation::flow_curve;
    const auto coefficient = pressureLossCoefficient(edgeData);
    return coefficient ? squareRootFlow(PressureHead(dp), *coefficient) : 0.0;
}

inline double calcFanFlow(double dp, const EdgeProperties& edgeData) {
    const auto curve = ventilation::flow_curve::FanCurve::at<false>(dp, edgeData);
    return curve.shutoffWeight * 0.0 + curve.middleWeight * curve.middleFlow
        + curve.lowPressureWeight * curve.lowPressureFlow + curve.freeFlowWeight * edgeData.q_max;
}

// 統一風量計算インターフェース。
// 戻り値は枝の指定方向を正とする体積流量 [m³/s]。
// law は resolveFlowLaw で問題作成時に決め、同じ区分をヤコビアンにも渡す。
inline double calculateUnifiedFlow(double dp, const EdgeProperties& edgeData, FlowLaw law) {
    switch (law) {
        case FlowLaw::Disabled: return 0.0;
        case FlowLaw::FixedVolume: return edgeData.current_vol;
        case FlowLaw::SimpleOpening: return calcSimpleOpeningFlow(dp, edgeData);
        case FlowLaw::Gap: return calcGapFlow(dp, edgeData);
        case FlowLaw::Fan: return calcFanFlow(dp, edgeData);
        case FlowLaw::PressureLoss: return calcPressureLossFlow(dp, edgeData);
        case FlowLaw::Unknown: return 0.0;
    }
    return 0.0;
}

// 開口・圧損の係数を密度 coefficientDensity [kg/m³] で評価する版（質量収支、#155）。
// 他の区分は上と同じ値を返す。
inline double calculateUnifiedFlow(double dp, const EdgeProperties& edgeData, FlowLaw law,
                                   double coefficientDensity) {
    using namespace ventilation::flow_curve;
    if (law == FlowLaw::SimpleOpening) {
        return squareRootFlow(PressureHead(dp), openingCoefficient(edgeData, coefficientDensity));
    }
    if (law == FlowLaw::PressureLoss) {
        const auto coefficient = pressureLossCoefficient(edgeData, coefficientDensity);
        return coefficient ? squareRootFlow(PressureHead(dp), *coefficient) : 0.0;
    }
    return calculateUnifiedFlow(dp, edgeData, law);
}

// Public/mutable-edge callers classify the current state on every call. This
// preserves fixed-flow overrides and enable/disable changes between timesteps.
inline double calculateUnifiedFlow(double dp, const EdgeProperties& edgeData) {
    return calculateUnifiedFlow(dp, edgeData, resolveFlowLaw(edgeData));
}

} // namespace FlowCalculation

