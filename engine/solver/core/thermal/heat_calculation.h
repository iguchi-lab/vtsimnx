#pragma once

#include "../../vtsim_solver.h"
#include "../../archenv/include/archenv.h"
#include <cmath>

// =============================================================================
// HeatCalculation - 熱流量計算の共通関数群
// =============================================================================

namespace HeatCalculation {

// 移流熱流量計算（advection）— 顕熱（乾き空気 cp）
inline double calcAdvectionHeat(double sourceTemp, double targetTemp, const EdgeProperties& edgeData) {
    double flowRate = edgeData.flow_rate; // m3/s
    if (std::abs(flowRate) < archenv::FLOW_RATE_MIN) return 0.0;
    
    double mDotCp = archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR * flowRate *
                    edgeData.advection_density_ratio;
    // 符号付き風量に基づいた熱移動量（source -> target 向きを正とする）
    // flowRate > 0 のとき: mDotCpAbs * (sourceTemp - targetTemp)
    // flowRate < 0 のとき: mDotCpAbs * (targetTemp - sourceTemp)
    return mDotCp * (sourceTemp - targetTemp);
}

// 移流熱流量（湿り空気エンタルピー）: mDot * (h_src - h_dst)
inline double calcAdvectionHeatMoist(double sourceTemp,
                                    double sourceX,
                                    double targetTemp,
                                    double targetX,
                                    const EdgeProperties& edgeData) {
    double flowRate = edgeData.flow_rate;
    if (std::abs(flowRate) < archenv::FLOW_RATE_MIN) return 0.0;
    const double mDot = archenv::DENSITY_DRY_AIR * flowRate * edgeData.advection_density_ratio;
    const double hSrc = archenv::total_enthalpy_from_x(sourceTemp, sourceX);
    const double hTgt = archenv::total_enthalpy_from_x(targetTemp, targetX);
    return mDot * (hSrc - hTgt);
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


