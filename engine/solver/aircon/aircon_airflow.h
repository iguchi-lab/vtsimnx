#pragma once

#include "aircon/fan_speed_fixed_point.h"
#include "aircon/heating_fan_speed_search.h"
#include "aircon/aircon_onoff.h"
#include "aircon/aircon_operation_mode.h"
#include "network/ventilation_network.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>

class ThermalNetwork;

namespace aircon::airflow {

bool connectedAirconFan(const Graph& graph, Edge e, const std::string& key);

// Running fan only. OFF and circulation-only flow are separate states.
// The slope is the generalized derivative used by the Newton speed row.
struct FanProjection {
    double load;
    bool atMinimum;
    double slope;
};

inline FanProjection projectRunningFan(double demand, double minimum, double rated) {
    const double floor = minimum > 0. && std::isfinite(minimum) ? minimum : 0.;
    return {std::min(std::max(demand, floor), rated), demand <= floor,
            demand > floor && demand < rated ? 1. : 0.};
}

double minimumProcessHeatW(const VertexProperties& node, OperationMode mode);
void applyFanAffinity(EdgeProperties& edge, double speedRatio);
bool isDuctCentralModel(const VertexProperties& nodeProps);

// Temperature-controlled duct equipment uses the same fan and coil
// command whether the return is direct or remote. Topology is checked
// by the trial, not by the location of the requested temperature.
inline bool ductTemperatureControl(const VertexProperties& ac) {
    // Humidity demand is a cooling constraint, not a heating command.
    return isDuctCentralModel(ac) &&
           (ac.control_mode==AirconControlMode::TemperaturePriority || ac.current_mode==AirconRequestedMode::Heating);
}
inline bool remoteDuctTemperatureControl(const VertexProperties& ac) {
    return ductTemperatureControl(ac) && ac.in_node!=ac.set_node;
}

// A Newton startup can use the requested setpoint before an ON state
// is committed. Fan retries additionally need a solved sensible demand.
inline bool atRequestedSetpoint(const VertexProperties& ac) {
    return !ac.aircon_step.aircon_flow_unmet_boost &&
           ac.current_pre_temp == ac.current_requested_pre_temp;
}

// A refresh starts from an existing limit. A new trial must use the
// requested temperature, even when applyPreset has just switched the unit on.
inline bool eligibleDuctTrial(const VertexProperties& ac, bool refresh, bool capacityEnabled) {
    using State = AirconControlState;
    if (!ductTemperatureControl(ac)) return false;
    if (refresh) return capacityEnabled && ac.aircon_control_state == State::CapacityLimited;
    const bool starting = capacityEnabled && ac.on && ac.aircon_control_state == State::Off;
    return (starting || ac.aircon_control_state == State::SetpointControlled) && atRequestedSetpoint(ac);
}

inline bool solvedDuctSetpoint(const VertexProperties& ac) {
    return ac.on && ductTemperatureControl(ac) &&
           ac.aircon_control_state == AirconControlState::SetpointControlled &&
           atRequestedSetpoint(ac) && std::isfinite(ac.required_heat_w);
}

std::optional<double> designFlowM3s(const VertexProperties& unit, OperationMode mode);

// Position in graph.edges(), matching the Jacobian flow columns, not Edge::id.
std::optional<std::size_t> ratedIntakeIndex(const Graph& graph, const VertexProperties& unit);

// 還気（in_node -> 空調）と吹出（空調 -> out）の fixed_flow を同じ風量に揃える。
// 向きはビルダーと同じく、吸込は空調へ入り、吹出は空調から出る（どちらも枝方向に +q）。
// in == out のループでも吹出を逆符号にしない。変更があれば true。
bool updateDuctCentralCircuitFixedFlows(VentilationNetwork& ventNetwork,
                                        const std::string& inNode,
                                        const std::string& airconNode,
                                        double targetFlowM3s,
                                        double flowTolM3s);

enum class FanSpeedUpdate { Direct, IncreaseOnly, Damped };

// DUCT_CENTRAL の最終目標書き込みと、候補を作る試行の判定は別の尺度。
constexpr double kFanRatioTol = 1e-5;              // [-] 最終速度比
constexpr double kFanTrialRatioTol = 1e-3;         // [-] 速度候補・増風予測の切替幅
constexpr double kCircuitFlowTolM3s = 1e-4;        // [m3/s] 回路 fixed_flow
constexpr double kMinCircuitFlowTolM3s = 1e-6;     // [m3/s]
constexpr double kAbsFlowSnapM3s = 1e-4;           // [m3/s] 極小目標を 0 へ
constexpr double kAbsFlowMatchM3s = 1e-3;          // [m3/s] 達成と目標の一致
constexpr double kCandidateFlowTolM3s = 1e-6;      // [m3/s] 湿度候補・暖機
constexpr double kExistingFlowSkipM3s = 1e-4;      // [m3/s] prepare で既に風量あり
constexpr double kCapacityBoostFlowM3s = 1e-4;     // [m3/s] 能力超過時の増風

// 決まった目標風量を書く。ファン枝があれば相似だけ、無ければ還気・吹出の fixed_flow。
// 目標の式と「書いてよいか」の除外は呼び出し側。
struct DuctCentralFlowWrite {
    double ratioTol = kFanRatioTol;
    double fixedFlowTolM3s = kCircuitFlowTolM3s;
    FanSpeedUpdate fanUpdate = FanSpeedUpdate::Direct;
    HeatingFanSpeedSearch* search = nullptr;
    FanSpeedFixedPoint* fixedPoint = nullptr;  // Damped の歩幅を決める。無ければ中点へ進む
    bool* fanPresent = nullptr;
    bool requireIntakeForFixedFlow = false;
    // 固定風量は target がこの値+fixedFlowTol を超えるときだけ書く（内側の先行増風）。
    std::optional<double> increaseFixedFlowAbove = std::nullopt;

    static DuctCentralFlowWrite humidityCandidate() {
        return {kCandidateFlowTolM3s, kCandidateFlowTolM3s};
    }
};

// subtype=aircon のファン枝があるとき、負荷比 λ=targetFlow/V_dsgn で定格 PQ を相似縮小する。
// q' = λ q_rated、p' = λ² p_rated。実風量は圧力計算の交点であり、枝へ vol は書かない。
// fanPresent が非 null なら、対象ファン枝の有無を返す。曲線が変わったとき true。
// Damped は割線法または中点で速度比を更新。収束判定は緩和前の目標差を使う。
bool updateDuctCentralFanAffinity(VentilationNetwork& ventNetwork,
                                const VertexProperties& nodeProps,
                                OperationMode operationMode,
                                double targetFlowM3s,
                                const DuctCentralFlowWrite& write);

bool applyDuctCentralTargetFlow(VentilationNetwork& ventNetwork,
                                const VertexProperties& nodeProps,
                                OperationMode operationMode,
                                double targetFlowM3s,
                                const DuctCentralFlowWrite& write);

// Reduced heat/speed solve. Local to a single inner solve.
struct HeatSpeedTrial {
    FanSpeedFixedPoint root;
    unsigned passes = 0;
    // The outer capacity retry or an active operating-point search owns speed.
    static bool shouldTry(bool holdFanSpeed) {
        return !holdFanSpeed;
    }
    static bool allowOppositeFloor(bool startup, unsigned pass, bool floor, double speed) {
        return startup && pass == 0 && floor && speed >= 1.0 - kFanTrialRatioTol && speed <= 1.0;
    }
    bool startup = false;
    bool lateCorrection = false;
    bool correct(VentilationNetwork&, const ThermalNetwork&, HeatingFanSpeedSearch*);
};

// 冷暖房の設定温度拘束を小風量で解くと、内側連成が風量補正前に発散しうる。
// 候補の必要負荷に応じてファン速度または fixed_flow を増やす。
// 温度候補は呼び出し側で破棄して解き直す。
// 減速・ON/OFF・能力制限・最低能力ホールドの決定は外側制御に残す。
bool increaseAirflowForCoupledSolve(VentilationNetwork& ventNetwork,
                                    const ThermalNetwork& thermal,
                                    std::ostream& logs,
                                    bool logEnabled, HeatingFanSpeedSearch* search = nullptr);

// Discard a divergent fixed-speed cooling trial and re-solve at higher flow.
bool retryCoolingFan(VentilationNetwork& ventilation, const ThermalNetwork& thermal);

// Reject an overheated trial or, when supplied, a drift at this fan's outlet.
bool retryHeatingFan(VentilationNetwork& ventNetwork,
                     const ThermalNetwork& thermal,
                     double maximumTemperature,
                     HeatingFanSpeedSearch& search,
                     std::ostream& logs,
                     const std::string* driftingOutlet = nullptr);

// 設定温度制御の DUCT_CENTRAL が、連成温度範囲を運転モードと逆向きに越えたとき
// （暖房 T < temperatureAbsMin、冷房 T > temperatureAbsMax）その機器キーを返す。
// 対象は本体の calc_t、または有効な subtype=aircon 吹出先。該当なしは空文字。
// 複数台は回路網の頂点順の先頭1台。
inline bool oppositeOutlet(const VertexProperties& unit, double t, double lower, double upper) {
    return unit.on && unit.control_mode == AirconControlMode::TemperaturePriority &&
        unit.aircon_control_state == AirconControlState::SetpointControlled &&
        isDuctCentralModel(unit) && std::isfinite(t) &&
        ((unit.current_mode == AirconRequestedMode::Heating && t < lower) ||
         (unit.current_mode == AirconRequestedMode::Cooling && t > upper));
}

std::string oppositeModeOutletAircon(const ThermalNetwork& thermal,
                                     const VentilationNetwork& ventilation,
                                     double temperatureAbsMin,
                                     double temperatureAbsMax);

// 風量比に使う基準熱量。計測コイル熱は室温が自由なときだけ。
struct FlowHeatBasis {
    double heatW = 0.0;
    const char* label = "計測処理熱";
    bool exogenous = false;
    bool unmetBoost = false;
};

// 未達で Q_max 風量へ入る温度差、およびその状態を維持する温度差。
// 入る側は 0.5 K を超えた未達。出る側は設定に届くまで Q_max を維持し、
// 19.4°C↔19.6°C で |Qreq|↔Q_max が入れ替わるのを防ぐ。
// 暖房では風量を上げると室温も上がるので、min_process と違いステップ内固定はしない。
constexpr double kUnmetEnterK = 0.5;
constexpr double kUnmetExitK = 0.0;

FlowHeatBasis selectFlowHeatBasis(const VertexProperties& nodeProps,
                                  OperationMode operationMode,
                                  double measuredHeatW,
                                  double controlledRoomTemp,
                                  bool previouslyUnmetBoost = false);

// 基準熱量から目標風量 [m3/s] を求める。
// - 熱量 <= 0 → zeroLoadFlowM3s（既定 0。換気用の零負荷風量）
// - minProcessHeatW > 0 かつ 0 < 熱量 <= minProcessHeatW
//     → V_dsgn * minProcessHeatW/Q.rtd（最低能力時の最低風量）
// - それ以上は V_dsgn * clamp(熱量/Q.rtd, 0, 1)
// ON/OFFホールド履歴は風量を固定しない。正の負荷で下限の前後は連続。
// カタログ Q.min は使わない。heldAtMinimum が非 null なら最低能力風量のとき true。
std::optional<double> computeTargetFlowFromProcessedHeat(const VertexProperties& nodeProps,
                                                         OperationMode operationMode,
                                                         double processedHeatW,
                                                         double zeroLoadFlowM3s = 0.0,
                                                         double minProcessHeatW = 0.0,
                                                         bool* heldAtMinimum = nullptr);

} // namespace aircon::airflow
