#pragma once

#include <string>

namespace archenv {

// ====================================================================
// 物理定数
// ====================================================================

// 標準大気圧 [Pa]
constexpr double STANDARD_ATMOSPHERIC_PRESSURE = 101325.0;

// 乾燥空気の気体定数 [J/(kg·K)]
constexpr double GAS_CONSTANT_DRY_AIR = 287.055;

// 空気の比熱 [J/(kg·K)]
constexpr double SPECIFIC_HEAT_AIR = 1006.0;

// 水蒸気の定圧比熱 [J/(kg·K)]
constexpr double SPECIFIC_HEAT_WATER_VAPOR = 1846.0;

// 蒸発潜熱 [J/kg] (0℃基準)
constexpr double LATENT_HEAT_VAPORIZATION = 2500800.0;
// Temperature coefficient of vapor_latent_heat [J/(kg K)].
constexpr double LATENT_HEAT_VAPORIZATION_T_COEFF = 2366.8;

// 乾燥空気密度 [kg/m³] (標準状態)
constexpr double DENSITY_DRY_AIR = 1.2;

// ケルビンオフセット
constexpr double KELVIN_OFFSET = 273.15;

// 重力加速度 [m/s²]
constexpr double GRAVITY = 9.80665;

// 許容誤差（数値計算用）
constexpr double TOLERANCE_SMALL = 1e-10;
constexpr double TOLERANCE_MEDIUM = 1e-6;

// 最小流量 [kg/s]
constexpr double FLOW_RATE_MIN = 1e-10;

// 熱交換器面積定数
constexpr double A_F_HEX_SMALL = 0.2;
constexpr double A_E_HEX_SMALL = 6.2;
constexpr double A_F_HEX_LARGE = 0.3;
constexpr double A_E_HEX_LARGE = 10.6;

// PMV計算用定数
constexpr double PMV_OMEGA_DEFAULT = 0.5; // 旧公開定数との互換用（現在の求解では未使用）
constexpr double PMV_TOLERANCE = 1e-6;
constexpr int PMV_MAX_ITERATIONS = 100;

// ====================================================================
// ヘルパー関数
// ====================================================================

inline double absolute_temperature(double temp_c) {
    return temp_c + KELVIN_OFFSET;
}

// ====================================================================
// 空気物性計算関数
// ====================================================================

double air_density(double temp_c);
double air_heat_capacity(double volume_m3, double temp_c);
double air_specific_heat(double x);
double vapor_latent_heat(double temp_c);

// ====================================================================
// 水蒸気圧計算関数
// ====================================================================

double saturation_vapor_pressure(double temp_c);
double vapor_pressure(double temp_c, double humidity);
double vapor_pressure_wet_bulb(double t_w, double t_d, double pressure);

// ====================================================================
// 絶対湿度計算関数
// ====================================================================

double absolute_humidity_from_vapor_pressure(double vapor_pressure);
double absolute_humidity(double temp_c, double humidity);
double absolute_humidity_slope(double temp_c, double humidity);

// ====================================================================
// エンタルピ計算関数
// ====================================================================

// Specific enthalpy of water vapour [J/kg water], also dh/dx at fixed T.
// Condensation releases vapor_latent_heat(T), leaving the liquid enthalpy.
constexpr double vapor_enthalpy(double temp_c) {
    return LATENT_HEAT_VAPORIZATION + SPECIFIC_HEAT_WATER_VAPOR * temp_c;
}

double sensible_enthalpy(double temp_c);
double latent_enthalpy_from_humidity(double temp_c, double humidity);
double latent_enthalpy_from_x(double temp_c, double x);
double total_enthalpy_from_humidity(double temp_c, double humidity);
double total_enthalpy_from_x(double temp_c, double x);

// ====================================================================
// PMV/PPD計算関数
// ====================================================================

// PMV計算用内部関数（実装の詳細）
namespace internal {
    double calc_R(double f_cl, double t_cl, double t_r);
    double calc_C(double f_cl, double h_c, double t_cl, double t_a);
    double calc_RC(double f_cl, double h_c, double t_cl, double t_a, double t_r);
}

double calc_PMV(double met, double w, double clo, double t_a, double h_a, double t_r, double v_a);
double pmv_to_ppd(double pmv);
double calc_PPD(double met, double w, double clo, double t_a, double h_a, double t_r, double v_a);

// ====================================================================
// 真菌指数計算関数
// ====================================================================

double calc_fungal_index(double relative_humidity_percent, double t);

// ====================================================================
// JIS規格条件
// ====================================================================

namespace jis {
    // 冷房時条件
    constexpr double T_C_IN = 27.0;      // 室内温度 [℃]
    constexpr double T_WB_C_IN = 19.5;   // 室内湿球温度 [℃]
    constexpr double T_C_EX = 35.0;      // 外気温度 [℃]
    constexpr double T_WB_C_EX = 27.0;   // 外気湿球温度 [℃]
    constexpr double X_C_IN = 0.0105;    // 室内絶対湿度 [kg/kg']
    constexpr double X_C_EX = 0.0205;    // 外気絶対湿度 [kg/kg']
    
    // 暖房時条件
    constexpr double T_H_IN = 20.0;      // 室内温度 [℃]
    constexpr double T_WB_H_IN = 14.0;   // 室内湿球温度 [℃]
    constexpr double T_H_EX = 7.0;       // 外気温度 [℃]
    constexpr double T_WB_H_EX = 6.0;    // 外気湿球温度 [℃]
    constexpr double X_H_IN = 0.0076;    // 室内絶対湿度 [kg/kg']
    constexpr double X_H_EX = 0.0052;    // 外気絶対湿度 [kg/kg']
    
    // ヘルパー関数
    inline double calc_x_from_wet_bulb(double t_wb, double t_d) {
        // 湿球温度から絶対湿度を計算
        double e_wb = vapor_pressure_wet_bulb(t_wb, t_d, STANDARD_ATMOSPHERIC_PRESSURE);
        return absolute_humidity_from_vapor_pressure(e_wb);
    }
    std::string validate_jis_conditions();
}

// ====================================================================
// ライブラリ情報
// ====================================================================

std::string get_library_info();

} // namespace archenv

