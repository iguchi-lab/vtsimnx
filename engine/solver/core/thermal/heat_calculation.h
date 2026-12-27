#pragma once

#include "../../vtsim_solver.h"
#include "core/thermal/thermal_moist_air.h"
#include <cmath>

// =============================================================================
// HeatCalculation - 熱流量計算の共通関数群
// =============================================================================

namespace HeatCalculation {

// 移流熱流量計算（advection）— 顕熱（乾き空気 cp）
inline double calcAdvectionHeat(double sourceTemp, double targetTemp, const EdgeProperties& edgeData) {
    return thermal_moist_air::advectionSensibleFluxW(
        sourceTemp, targetTemp, edgeData.flow_rate, edgeData.advection_density_ratio);
}

// 移流熱流量（湿り空気エンタルピー）: mDot * (h_src - h_dst)
inline double calcAdvectionHeatMoist(double sourceTemp,
                                    double sourceX,
                                    double targetTemp,
                                    double targetX,
                                    const EdgeProperties& edgeData) {
    return thermal_moist_air::advectionEnthalpyFluxW(
        sourceTemp, sourceX, targetTemp, targetX, edgeData.flow_rate, edgeData.advection_density_ratio);
}

// 伝導熱流量計算（conductance）
inline double calcConductionHeat(double sourceTemp, double targetTemp, const EdgeProperties& edgeData) {
    return edgeData.conductance * (sourceTemp - targetTemp);
}

// 発熱量計算（heat_generation）
inline double calcGenerationHeat(const EdgeProperties& edgeData) {
    return edgeData.current_heat_generation;
}

// 統一熱流量計算インターフェース（ブランチタイプに応じて適切な計算関数を呼び出す）
inline double calculateUnifiedHeat(double sourceTemp, double targetTemp, const EdgeProperties& edgeData,
                                   EdgeProperties::TypeCode type) {
    switch (type) {
        case EdgeProperties::TypeCode::Advection:
            return calcAdvectionHeat(sourceTemp, targetTemp, edgeData);
        case EdgeProperties::TypeCode::Conductance:
            return calcConductionHeat(sourceTemp, targetTemp, edgeData);
        case EdgeProperties::TypeCode::HeatGeneration:
            return calcGenerationHeat(edgeData);
        default:
            return 0.0;
    }
}

} // namespace HeatCalculation


