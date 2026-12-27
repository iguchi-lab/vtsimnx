#pragma once

#include "../../archenv/include/archenv.h"
#include "flow_curve_runtime.h"
#include "flow_law.h"

namespace ventilation {

// 質量収支（simulation.ventilation_balance="mass"、#155）での枝の質量流量。
// 密度は圧力求解の開始時に頂点ごとに評価した ρ(T)（高さ補正と同じ値）を渡す。

// 開口・圧損の係数 K=αA√(2/ρ_K) の ρ_K。体積収支と "rho0" では ρ0。
inline double coefficientDensity(double dp, double sourceDensity, double targetDensity) {
    const auto& tuning = flow_curve::runtimeTuning();
    if (!tuning.massBalance || !tuning.openingDensityUpwind) return archenv::DENSITY_DRY_AIR;
    return dp >= 0.0 ? sourceDensity : targetDensity;
}

inline bool usesUpwindMassDensity(FlowCalculation::FlowLaw law) {
    using FlowCalculation::FlowLaw;
    return law != FlowLaw::FixedVolume && law != FlowLaw::Disabled && law != FlowLaw::Unknown;
}

// ṁ/(ρ0·Q)。圧力駆動の枝は風上（流量の符号）の ρ(T)/ρ0。
// 指定風量（固定流量・vol・空調・HRV）は標準空気の体積とみなし 1。
inline double massFlowRatio(FlowCalculation::FlowLaw law, double flow,
                            double sourceDensity, double targetDensity) {
    if (!usesUpwindMassDensity(law)) return 1.0;
    return (flow >= 0.0 ? sourceDensity : targetDensity) / archenv::DENSITY_DRY_AIR;
}

} // namespace ventilation
