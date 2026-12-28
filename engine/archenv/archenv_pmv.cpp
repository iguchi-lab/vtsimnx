#include "include/archenv.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace archenv {

// ====================================================================
// PMV計算用内部関数
// ====================================================================

namespace internal {

    double calc_R(double f_cl, double t_cl, double t_r) {
        // 放射熱伝達: R = 3.96e-8 * f_cl * (T_cl⁴ - T_r⁴)
        double t_cl_k = t_cl + KELVIN_OFFSET;
        double t_r_k = t_r + KELVIN_OFFSET;
        return 3.96e-8 * f_cl * (std::pow(t_cl_k, 4) - std::pow(t_r_k, 4));
    }

    double calc_C(double f_cl, double h_c, double t_cl, double t_a) {
        // 対流熱伝達: C = f_cl * h_c * (T_cl - T_a)
        return f_cl * h_c * (t_cl - t_a);
    }

    double calc_RC(double f_cl, double h_c, double t_cl, double t_a, double t_r) {
        // 総熱伝達: RC = R + C
        return calc_R(f_cl, t_cl, t_r) + calc_C(f_cl, h_c, t_cl, t_a);
    }

    double clothingTemperature(double skin, double I_cl, double f_cl,
                               double t_a, double t_r, double v_a) {
        // Radiation and convection are monotone in clothing temperature.
        // These physical endpoints bracket the clothing heat balance root.
        double lo = std::min({skin, t_a, t_r});
        double hi = std::max({skin, t_a, t_r});
        if (I_cl == 0.0 || lo == hi) return skin;
        const double h_forced = 12.1 * std::sqrt(v_a);
        for (int iteration = 0; iteration < PMV_MAX_ITERATIONS; ++iteration) {
            const double t_cl = lo + (hi - lo) / 2.0;
            const double h_c = std::max(2.38 * std::pow(std::abs(t_cl - t_a), 0.25), h_forced);
            const double residual = t_cl - skin + I_cl * calc_RC(f_cl, h_c, t_cl, t_a, t_r);
            if (std::abs(residual) <= PMV_TOLERANCE) return t_cl;
            if (residual > 0.0) hi = t_cl;
            else lo = t_cl;
        }
        throw std::runtime_error("calc_PMV: clothing temperature did not converge.");
    }

} // namespace internal

// ====================================================================
// PMV/PPD計算関数
// ====================================================================

double calc_PMV(double met, double w, double clo, double t_a, double h_a, double t_r, double v_a) {
    for (double value : {met, w, clo, t_a, h_a, t_r, v_a}) {
        if (!std::isfinite(value)) throw std::invalid_argument("PMV inputs must be finite.");
    }
    if (met < 0.0 || w < 0.0 || clo < 0.0 || v_a < 0.0 || h_a < 0.0 || h_a > 100.0)
        throw std::invalid_argument("Invalid PMV input range.");

    // 基本パラメータ計算
    double M = met * 58.2;      // 代謝量 [W/m²]
    double I_cl = clo * 0.155;  // 着衣熱抵抗 [m²·K/W]

    // 着衣面積係数
    double f_cl = (I_cl < 0.078) ? (1.00 + 1.290 * I_cl) : (1.05 + 0.645 * I_cl);

    const double skin = 35.7 - 0.028 * (M - w);
    if (std::min({t_a, t_r, skin}) <= -KELVIN_OFFSET || !std::isfinite(skin))
        throw std::invalid_argument("PMV temperatures must be above absolute zero.");
    const double t_cl = internal::clothingTemperature(skin, I_cl, f_cl, t_a, t_r, v_a);

    // 最終的な対流熱伝達率
    double h_c = std::max(2.38 * std::pow(std::abs(t_cl - t_a), 0.25), 
                          12.1 * std::sqrt(v_a));

    // 水蒸気圧計算（Python版のe(t_a, h_a)関数相当）
    double e = archenv::vapor_pressure(t_a, h_a);

    // 各種熱損失計算
    double E_d = 3.05e-3 * (5733 - 6.99 * (M - w) - e);           // 拡散による潜熱損失
    double E_s = 0.42 * std::max(0.0, M - w - 58.15);                        // 発汗による潜熱損失
    double E_re = 1.7e-5 * M * (5867 - e);                        // 呼吸による潜熱損失
    double C_re = 0.0014 * M * (34 - t_a);                        // 呼吸による顕熱損失

    // 熱負荷計算
    double L = (M - w) - E_d - E_s - E_re - C_re - internal::calc_RC(f_cl, h_c, t_cl, t_a, t_r);

    // PMV計算
    double PMV = (0.303 * std::exp(-0.036 * M) + 0.028) * L;

    return PMV;
}

double pmv_to_ppd(double pmv) {
    // PPD = 100 - 95 * exp(-0.03353 * PMV⁴ - 0.2179 * PMV²)
    return 100.0 - 95.0 * std::exp(-0.03353 * std::pow(pmv, 4) - 0.2179 * std::pow(pmv, 2));
}

double calc_PPD(double met, double w, double clo, double t_a, double h_a, double t_r, double v_a) {
    double pmv = calc_PMV(met, w, clo, t_a, h_a, t_r, v_a);
    return pmv_to_ppd(pmv);
}

} // namespace archenv 
