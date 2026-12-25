#pragma once

#include <archenv.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

// === 物理定数 ===
namespace PhysicalConstants {
    // archenv から参照（solver側での重複定義を避け、単位系も archenv に揃える）
    inline constexpr double DENSITY_DRY_AIR = archenv::DENSITY_DRY_AIR;                 // [kg/m³]
    inline constexpr double SPECIFIC_HEAT_AIR = archenv::SPECIFIC_HEAT_AIR;             // [J/(kg·K)]
    inline constexpr double LATENT_HEAT_VAPORIZATION = archenv::LATENT_HEAT_VAPORIZATION; // [J/kg] (0℃基準)

    inline constexpr double DEFAULT_VENTILATION_RATE = 28.2; // デフォルト換気量 [m³/min]
}

// === 許容誤差定数 ===
namespace ToleranceConstants {
    inline constexpr double TEMPERATURE_TOLERANCE = 1e-3; // 温度許容誤差 [K]
    inline constexpr double CAPACITY_TOLERANCE = 1e-6;    // 能力許容誤差
    inline constexpr double BOUNDS_TOLERANCE = 1e-6;      // 境界値許容誤差 [K]
    inline constexpr double DEFAULT_HUMIDITY = 0.0;       // デフォルト湿度
    inline constexpr double DEFAULT_LATENT_HEAT = 0.0;    // デフォルト潜熱
}

// 型エイリアス（外部I/F向け: 可読性優先）
using PressureMap    = std::map<std::string, double>;                         // {node} -> [Pa]
using FlowRateMap    = std::map<std::pair<std::string, std::string>, double>; // {source, target} -> [m³/s]
using FlowBalanceMap = std::map<std::string, double>;                         // {node} -> [m³/s] 体積流量収支（mass では Σṁ/ρ0）

// One trial branch sample, in ventilation edge order. Humidity assembly
// reads volume/densityRatio; the coupled Newton solver also uses mass and derivatives.
// Keep volume and densityRatio first for flow-only samples used by tests.
struct TrialVentilationFlow {
    double volume = 0.;       // signed m3/s
    double densityRatio = 1.; // dry-air mass conversion relative to reference density
    double mass = 0.;         // signed kg/s
    double dp = 0.;           // mass derivative wrt source minus target pressure [kg/(s Pa)]
    double ts = 0., tt = 0.;  // temperature derivatives including buoyancy [kg/(s K)]
    double xs = 0., xt = 0.;  // mass derivatives wrt humidity ratio
};

// 内部計算用: 頂点番号で引く圧力 [Pa]。値のない頂点は NaN。
using VertexPressures = std::vector<double>;

using TemperatureMap = std::map<std::string, double>;                         // {node} -> [K]
using HeatRateMap    = std::map<std::pair<std::string, std::string>, double>; // {source, target} -> [W]
using HeatBalanceMap = std::map<std::string, double>;                         // {node} -> [W]

using AirconDataMap = std::map<std::string, double>; // {node} -> [値]

// シミュレーション定数を格納する構造体
namespace ArtifactIO { class OutputSelection; }

struct SimulationConstants {
    std::string startTime;
    std::string endTime;
    int timestep;
    int length;
    double ventilationTolerance; // 圧力ソルバ: calc_p ノード体積流量収支の最大絶対値許容 [m³/s]
    // 0 以下なら archenv::TOLERANCE_SMALL。小差圧線形化の切替圧力差 [Pa]（#148）。
    double pressureFlowLinearLimitPa = 0.0;
    // 0 以下なら archenv::TOLERANCE_MEDIUM。ファン tanh 平滑化幅 [Pa]（#149）。
    double fanCurveSmoothingWidthPa = 0.0;
    // 受理: max_i(|balance_i| - rtol·Σ_j|Q_ij|) ≤ ventilationTolerance（#150）。0 で従来の絶対のみ。
    double ventilationBalanceRelativeTolerance = 0.0;
    // simulation.ventilation_balance（#155）。true（既定 "mass"／キーなし）は質量収支・移流 ρ(T)·Q。
    // false（明示 "volume"）は互換用の体積収支・移流 ρ0·Q。
    bool ventilationMassBalance = true;
    bool ventilationMoistDensity = false; // #333: total density for pressure, dry mass for transport
    // simulation.ventilation_opening_density="rho0"。mass のときだけ有効で、開口・圧損の係数を ρ0 に戻す。
    bool ventilationOpeningDensityRho0 = false;
    // thermalTolerance は後方互換の代表値（空調温度差 [K]）。
    // 用途別の正本は以下3つ（パーサ未指定時は thermal と同じ値で埋める）。
    double thermalTolerance;
    double airconTemperatureToleranceK = 0.0;                 // 空調ON/OFF判定 [K]
    // 停止後の再起動ヒステリシス床 [K]。0 で床なし（帯 = aircon_temperature）。
    // 未指定時の通常暖房は時間ステップ側で 0.1 K として求解する。
    double airconRestartBandK = 0.01;
    bool airconRestartBandExplicit = false;
    // 最小 ON/OFF 継続 [timesteps] と ON/OFF 制御の間引き（0 = 無効・従来どおり）
    std::uint32_t airconMinOnTimesteps = 0;
    std::uint32_t airconMinOffTimesteps = 0;
    std::uint32_t airconControlIntervalTimesteps = 0;
    double thermalBalanceToleranceW = 0.0;                    // 1回の熱計算の熱収支RMSE合否 [W]（採用状態は温度欠損）
    double thermalLinearResidualRelativeTolerance = 0.0;      // DirectT の max|Ax-b| / max(1,|b|) 相対許容
    double convergenceTolerance;
    // 追加: 圧力-熱の連成反復の停止判定に使う許容誤差（0以下なら convergenceTolerance を使用）
    // 単位: pressure [Pa], temperature [K]
    double couplingPressureTolerance = 0.0;
    double couplingTemperatureTolerance = 0.0;
    // 湿気連成（x/w）の停止判定。0以下なら convergenceTolerance を使用。
    double couplingHumidityTolerance = 0.0;
    // 反復上限（正の整数）。パーサ未指定時は 100。
    // maxCoupling / maxAircon が 0 のときは maxInnerIterations を実効値として使う。
    std::size_t maxInnerIterations = 100;
    std::size_t maxCouplingIterations = 0;
    std::size_t maxAirconControlIterations = 0;
    // 3ネットワーク連成の有効化（既定ON）
    bool moistureCouplingEnabled = true;
    // 内側反復での緩和係数（0<alpha<=1）。1.0=緩和なし
    double humidityRelaxation = 1.0;
    // 温度 Picard 緩和の上限。実際の係数は周期2/発散検知でさらに下げる
    double temperatureRelaxation = 1.0;
    // 潜熱フィードバック緩和（既定 0.5。1.0 は振動しやすい）
    double latentRelaxation = 0.5;
    // 潜熱→熱: 0=Disabled（既定）, 1=廃止,
    // 2=FromPhaseChange（材料 moisture_conductance 相変化のみ）
    int latentCouplingMode = 0;
    // 換気移流・空気蓄熱・空調処理熱を湿り空気エンタルピー収支で解く（既定OFF）
    bool moistEnthalpyEnabled = false;
    // 湿気内部ソルバ（直接法）の残差許容誤差
    double humiditySolverTolerance = 1e-9;
    // 潜熱源収束: |ΔQ| ≤ abs + rel * max(|Qold|,|Qnew|)
    double couplingLatentAbsoluteToleranceW = 1.0;
    double couplingLatentRelativeTolerance = 1e-3;
    bool pressureCalc;
    bool temperatureCalc;
    bool humidityCalc = false;
    // X feeds back into heat through enthalpy or into pressure through density.
    bool needsCoupledHumidity() const {
        return moistEnthalpyEnabled || (humidityCalc && ventilationMoistDensity);
    }
    bool concentrationCalc = false;
    bool concentrationMixingRatio = false; // per_volume (default) / mixing_ratio (#332)
    // 追加: ログ・出力制御
    // 0: silent, 1: normal, 2: verbose, 3: debug
    int logVerbosity = 1;
    // フォールバック詳細ログを有効化
    bool logFallbackDetails = true;
    // フォールバック関連の補助出力(csv/txt)を有効化
    bool exportFallbackArtifacts = true;
    // 外壁風圧の固定圧ノード。未指定なら calc_p=false の全ノード。
    // 空配列は風圧継続を無効化する。
    std::optional<std::vector<std::string>> windPressureNodes;
    bool useCondensedThermal = false; // explicit condensed
    bool autoCondensedThermal = false; // enabled when omitted in simulation JSON
    // Non-owning, scoped to the app loop. Set after the first schema is written.
    const ArtifactIO::OutputSelection* outputSelection = nullptr;
};

// With Eigen, condensation is useful for layer-dominated networks even
// without air conditioning (#658). Keep small systems on direct reuse.
// Explicit mode wins; the size boundary is a measured heuristic.
inline bool preferThermalCondensation(std::size_t rows, std::size_t layers) {
    return rows >= 768 && layers >= rows - rows / 10;
}

// thermalTolerance のみ設定したテスト/旧コード向けの実効値。
inline double effectiveAirconTemperatureToleranceK(const SimulationConstants& c) noexcept {
    return (c.airconTemperatureToleranceK > 0.0) ? c.airconTemperatureToleranceK : c.thermalTolerance;
}
inline double effectiveThermalBalanceToleranceW(const SimulationConstants& c) noexcept {
    return (c.thermalBalanceToleranceW > 0.0) ? c.thermalBalanceToleranceW : c.thermalTolerance;
}
inline double effectiveThermalLinearResidualRelativeTolerance(const SimulationConstants& c) noexcept {
    return (c.thermalLinearResidualRelativeTolerance > 0.0)
               ? c.thermalLinearResidualRelativeTolerance
               : c.thermalTolerance;
}

inline double effectiveVentilationBalanceRelativeTolerance(const SimulationConstants& c) noexcept {
    return (c.ventilationBalanceRelativeTolerance > 0.0) ? c.ventilationBalanceRelativeTolerance : 0.0;
}


