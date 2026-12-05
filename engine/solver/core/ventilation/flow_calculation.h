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
// 戻り値は体積流量 [m³/s]。updateFlowRatesInGraph と同じ有効／固定判定を使う。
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

// Public/mutable-edge callers classify the current state on every call. This
// preserves fixed-flow overrides and enable/disable changes between timesteps.
inline double calculateUnifiedFlow(double dp, const EdgeProperties& edgeData) {
    return calculateUnifiedFlow(dp, edgeData, resolveFlowLaw(edgeData));
}

} // namespace FlowCalculation

