#pragma once

#include "../../archenv/include/archenv.h"

#include <cmath>
#include <cstddef>
#include <vector>

// 湿り空気エンタルピー（換気移流・空気蓄熱）の薄いラッパ。
// 正本は archenv::total_enthalpy_from_x / air_specific_heat。

namespace thermal_moist_air {

inline double moistAirCp(double x) {
    return archenv::air_specific_heat(x);
}

inline double moistAirEnthalpy(double tempC, double x) {
    return archenv::total_enthalpy_from_x(tempC, x);
}

// Signed specific enthalpy change [J/kg dry air] along the air path.
inline double enthalpyRise(double tIn, double xIn, double tOut, double xOut) {
    return moistAirEnthalpy(tOut,xOut) - moistAirEnthalpy(tIn,xIn);
}

// 符号付き質量流量 [kg/s]（flowRate [m3/s], 乾き空気密度）
inline double massFlowKgPerS(double flowRateM3s) {
    return archenv::DENSITY_DRY_AIR * flowRateM3s;
}

// 診断: エンタルピー流量 H_dot = mDot * (h_src - h_dst) [W]
// flowRate の符号規約は calcAdvectionHeat と同じ（source→target 正）。
inline double advectionEnthalpyFluxW(double tSrc,
                                    double xSrc,
                                    double tDst,
                                    double xDst,
                                    double flowRateM3s, double densityRatio = 1.) {
    if (std::abs(flowRateM3s) < archenv::FLOW_RATE_MIN) return 0.0;
    const double mDot = massFlowKgPerS(flowRateM3s) * densityRatio;
    return mDot * enthalpyRise(tDst,xDst,tSrc,xSrc);
}

// 診断: 現行顕熱 Q_sens = ρ cp_dry Q (T_src - T_dst)
inline double advectionSensibleFluxW(double tSrc, double tDst, double flowRateM3s, double densityRatio = 1.) {
    if (std::abs(flowRateM3s) < archenv::FLOW_RATE_MIN) return 0.0;
    const double mDotCp =
        archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR * flowRateM3s * densityRatio;
    return mDotCp * (tSrc - tDst);
}

// 空調処理熱 [W]（大きさ・正）: モード向きの mDot*|Δh|
// heating: mDot*(h_out-h_in)、cooling: mDot*(h_in-h_out)。逆向きは 0。
inline double processedEnthalpyHeatW(double tIn,
                                    double xIn,
                                    double tOut,
                                    double xOut,
                                    double flowRateM3s,
                                    bool heating) {
    if (std::abs(flowRateM3s) < archenv::FLOW_RATE_MIN) return 0.0;
    const double mDot = massFlowKgPerS(std::abs(flowRateM3s));
    const double dh = (heating ? 1. : -1.) * enthalpyRise(tIn,xIn,tOut,xOut);
    return (dh > 0.0) ? (mDot * dh) : 0.0;
}

// Fan control uses actual volume in the sensible formulation. Moist
// enthalpy duty uses equivalent dry-air volume, as in the equipment model.
inline double coilDutyFlow(double volume, double densityRatio, bool moist) {
    return moist ? volume * densityRatio : volume;
}

// Symmetric split of Δh: cp(mean x) ΔT + (Lv + cp_v mean T) Δx.
// Only the first term drives airflow. The dry network retains its fixed cp.
inline double signedSensibleHeatW(double tIn, double xIn, double tOut, double xOut,
                                  double equivalentFlow, bool moist) {
    if (!(equivalentFlow > archenv::FLOW_RATE_MIN)) return 0.0;
    const double cp = moist ? moistAirCp(0.5 * (xIn + xOut)) : archenv::SPECIFIC_HEAT_AIR;
    return massFlowKgPerS(equivalentFlow) * cp * (tOut - tIn);
}

// 空調の符号付き処理熱量 [W]（暖房正・冷房負）: mDot*(h_out - h_in)
// 能力チェック用の processedEnthalpyHeatW と異なり、逆向きも符号付きで返す。
inline double signedProcessedHeatW(double tIn,
                                   double xIn,
                                   double tOut,
                                   double xOut,
                                   double flowRateM3sAbs,
                                   bool moistEnthalpy) {
    if (!(flowRateM3sAbs > archenv::FLOW_RATE_MIN)) return 0.0;
    const double mDot = massFlowKgPerS(flowRateM3sAbs);
    if (moistEnthalpy) {
        return mDot * enthalpyRise(tIn,xIn,tOut,xOut);
    }
    return mDot * archenv::SPECIFIC_HEAT_AIR * (tOut - tIn);
}

// DirectT 組立へ渡すコンテキスト（TopologyCache が保持）
struct MoistAssembleContext {
    bool enabled = false;
    double dt = 0.0; // [s] SimulationConstants.timestep
    // タイムステップ初期湿度 x_n（頂点インデックス）。未設定時は current_x を x_n とする。
    const std::vector<double>* humidityXnByVertex = nullptr;
    // An active dedicated air branch already carries the full vapour storage.
    std::vector<bool> dedicatedStorage;
};

// 空気体積からの ρV/Δt（付加熱容量を含まない）
inline double rhoVOverDtFromVolume(double volumeM3, double dt) {
    if (!(dt > 0.0) || !(volumeM3 > 0.0)) return 0.0;
    return archenv::DENSITY_DRY_AIR * volumeM3 / dt;
}

} // namespace thermal_moist_air
