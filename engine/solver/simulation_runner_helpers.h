#pragma once

#include "network/humidity_network.h"
#include "vtsim_solver.h"

#include <limits>
#include <cmath>
#include <cstddef>
#include <vector>

class VentilationNetwork;

namespace simulation {
namespace detail {

void convertDoublesToF32(std::vector<float>& dst, const std::vector<double>& src);
double calculateMaxAbsDiff(const std::vector<double>& oldValues, const std::vector<double>& newValues);
double calculateTemperatureChangeByVertex(const Graph& graph, const std::vector<double>& prevTemps,
                                          std::size_t* dominant = nullptr, double* signedDelta = nullptr);

// 単一空調の連成反復で大きな温度差がゆっくり減衰する二周期を検出する。
// 許容値付近の振動検出や圧力の精密化とは独立に、次の温度更新だけを緩和する。
struct LargeTemperatureOscillation {
    std::size_t vertex = 0;
    double previous = 0.0;
    unsigned reversals = 0;

    bool update(std::size_t index, double change, double tolerance) {
        constexpr unsigned minReversals = 6;
        constexpr double minAmplitudeRatio = 0.90;
        const double magnitude = std::abs(change);
        const bool large = magnitude > 10.0 * tolerance;
        if (large && index == vertex && previous * change < 0.0 &&
            magnitude >= minAmplitudeRatio * std::abs(previous)) {
            ++reversals;
        } else {
            reversals = 0;
        }
        vertex = index;
        previous = large ? change : 0.0;
        return reversals >= minReversals;
    }
};

// 同じ節点で温度変化が許容値付近を往復する場合だけ、次の更新を緩和する。
// 履歴は内側連成ループごとに破棄し、緩和前の収束判定には使わない。
struct TemperatureOscillation {
    std::size_t vertex = 0;
    double previous = 0.0;
    unsigned reversals = 0;
    unsigned nearSteps = 0;
    unsigned signChanges = 0;

    unsigned bandSteps = 0;
    unsigned localReversals = 0;
    unsigned switches = 0;

    // 最大変化節点が入れ替わっても、同一節点で連続して観測した
    // 反転だけを集計する。異なる節点の符号は比較しない。
    bool switchingCycle() const {
        return bandSteps >= 24 && switches >= 2 && localReversals >= 8;
    }

    // 圧力更新を挟んで同符号の温度差が数回続く周期も拾う。
    bool persistentCycle() const {
        return (nearSteps >= 12 && signChanges >= 4) || switchingCycle();
    }

    bool update(std::size_t index, double change, double tolerance, bool trackSmall = false) {
        const double magnitude = std::abs(change);
        constexpr unsigned minReversals = 6;
        constexpr double minAmplitudeRatio = 0.75;
        const bool nearTolerance = (magnitude >= tolerance || (trackSmall && magnitude > 0.0)) &&
                                   magnitude <= 10.0 * tolerance;
        if (!nearTolerance) {
            bandSteps = localReversals = switches = 0;
        } else {
            if (bandSteps > 0 && vertex != index) ++switches;
            if (vertex == index && previous * change < 0.0) ++localReversals;
            ++bandSteps;
        }
        if (!nearTolerance || vertex != index) {
            nearSteps = signChanges = 0;
        }
        if (nearTolerance) {
            ++nearSteps;
            if (vertex == index && previous * change < 0.0) ++signChanges;
        }
        // 単発の反転や振幅の速い減衰には介入しない。
        if (nearTolerance && vertex == index && previous * change < 0.0 &&
            magnitude >= minAmplitudeRatio * std::abs(previous)) {
            ++reversals;
        } else {
            reversals = 0;
        }
        vertex = index;
        previous = nearTolerance ? change : 0.0;
        return reversals >= minReversals;
    }
};

bool humidityCouplingActive(const SimulationConstants& constants);
bool needsInnerCoupledIteration(const SimulationConstants& constants);
double couplingPressureTol(const SimulationConstants& constants);
double couplingTemperatureTol(const SimulationConstants& constants);
double couplingHumidityTol(const SimulationConstants& constants);
// 潜熱の許容差 [W]（仕様書 第6章 式 (6-2)）。scaleW は比較する潜熱の大きさ。
double couplingLatentTolW(const SimulationConstants& constants, double scaleW);

// 0 なら maxInnerIterations へフォールバック（テストで片方だけ上書きする用途）
std::size_t effectiveMaxCouplingIterations(const SimulationConstants& constants);
std::size_t effectiveMaxAirconControlIterations(const SimulationConstants& constants);

// 熱源の内部分離（合成は composeHeatSourcesIntoGraph）
struct SeparatedHeatSources {
    std::vector<double> scheduled;       // 入力スケジュール等
    std::vector<double> airconSensible;  // 空調顕熱
    std::vector<double> humidityLatent;  // 湿気潜熱フィードバック
};

void ensureHeatSourceVectors(SeparatedHeatSources& src, std::size_t nV);
void captureScheduledHeatSources(const Graph& graph, SeparatedHeatSources& src);
void composeHeatSourcesIntoGraph(Graph& graph, const SeparatedHeatSources& src);
double maxAbsLatentHeatChange(const std::vector<double>& prev,
                              const std::vector<double>& curr);

// 同ノード: Q_latent = -rho * V * L * (x_new - x_n) / dt [W]（実験モード）
// V<=0 は 0。raw を計算し、relaxation で prev と混合して humidityLatentOut に書く。
void updateLatentFromHumidityChange(const Graph& graph,
                                    const std::vector<double>& xN,
                                    double dt,
                                    double relaxation,
                                    std::vector<double>& humidityLatentInOut,
                                    std::vector<double>* rawOut = nullptr);

// 材料ノードのみ: Q = -L * m_phase, m_phase = -materialPhaseChange（正=蒸発）
void updateLatentFromPhaseChange(const Graph& graph,
                                 const MoistureBalanceTerms& bal,
                                 double relaxation,
                                 std::vector<double>& humidityLatentInOut,
                                    std::vector<double>* rawOut = nullptr);

void capturePrevTempsByVertex(const Graph& graph, std::vector<double>& prevTempsByVertex);
void captureXPrevByVertex(const Graph& graph, std::vector<double>& xPrev);
void captureWPrevByVertex(const Graph& graph, std::vector<double>& wPrev);
void capturePrevHumidityByVertex(const Graph& graph, std::vector<double>& prevHumidityByVertex);
double calculateHumidityChangeByVertex(const Graph& graph, const std::vector<double>& prevHumidityByVertex);
void relaxHumidityByVertex(Graph& graph,
                           VentilationNetwork& ventNetwork,
                           const std::vector<double>& prevHumidityByVertex,
                           double relaxation);
void relaxTemperatureByVertex(Graph& graph,
                              VentilationNetwork& ventNetwork,
                              const std::vector<double>& prevTemps,
                              double relaxation);
void restoreTemperaturesByVertex(Graph& graph,
                                 VentilationNetwork& ventNetwork,
                                 const std::vector<double>& prevTemps);
void invalidateAirconRequiredHeat(Graph& graph);
// 圧力–温度 Picard の温度緩和係数。configured を上限にし、
// 許容誤差の10倍を超え前反復から減らないとき 0.5、1回の混合変化は 20K まで。
// 許容付近の単調減少には緩和しない（許容付近で往復が続く場合は TemperatureOscillation）。内側連成が 1 回で終わる
// （状態量が温度だけのときなど）には掛けない。
// 熱解が非物理なら停止する。緩和後の小さい変化を収束の根拠にしない。
constexpr double kCouplingTemperatureMaxMixedStepK = 20.0;
constexpr double kCouplingTemperatureStallRelaxation = 0.5;
constexpr double kCouplingTemperatureAbsMin = -80.0;  // current_t と同じ単位（°C）
constexpr double kCouplingTemperatureAbsMax = 120.0;
// 湿気未知ノードの絶対湿度 [kg/kg(DA)]。微小な負値は数値誤差として許容する。
constexpr double kCouplingHumidityAbsMin = -1e-6;
constexpr double kCouplingHumidityAbsMax = 0.5;
double couplingTemperatureRelaxation(double configured,
                                     std::size_t coupledIter,
                                     double temperatureChange,
                                     double prevTemperatureChange,
                                     double temperatureTol);
inline bool couplingTemperatureUnphysical(double t) {
    return !std::isfinite(t) || t < kCouplingTemperatureAbsMin || t > kCouplingTemperatureAbsMax;
}
inline bool couplingHumidityUnphysical(double x) {
    return !std::isfinite(x) || x < kCouplingHumidityAbsMin || x > kCouplingHumidityAbsMax;
}
bool anyUnphysicalCalcTemperature(const Graph& graph);
bool anyUnphysicalCalcHumidity(const Graph& graph);
// 湿気未知ノード（calc_x=true）だけ x を xPrev に戻す。
// 空調吹出・外気など calc_x=false の固定境界は触らない（外側反復で更新した supplyX を保持する）。
void restoreUnknownHumidityStateToGraph(Graph& graph,
                                        VentilationNetwork& ventNetwork,
                                        const std::vector<double>& xPrev);
void restoreWPrevToGraph(Graph& graph, const std::vector<double>& wPrev);

struct CoupledDelta {
    double pressureChange = 0.0;     // [Pa]
    double temperatureChange = 0.0;  // [K]
    double humidityChange = 0.0;     // [kg/kg(DA)]
    double latentHeatChange = 0.0;   // |ΔQ| [W]
    double latentHeatScale = 0.0;    // max(|Qold|,|Qnew|) [W]
    // 1回目の反復で、熱計算に効く湿気側の量（潜熱・湿り空気比熱の x）が変わらず、
    // 圧力も温度・湿度の緩和もない。このとき熱→湿気の順に解いた1回目の解が確定解で、
    // 2回目は同じ温度を再現するだけなので省いてよい。
    bool firstPassExact = false;
    // 次の反復で見込まれる変化（CouplingChangePredictor）。見積もれないときは無限大。
    double nextPressureChange = std::numeric_limits<double>::infinity();     // [Pa]
    double nextTemperatureChange = std::numeric_limits<double>::infinity();  // [K]
    double nextHumidityChange = std::numeric_limits<double>::infinity();     // [kg/kg(DA)]
};

// 圧力→熱→湿気の順に解く反復では、次の圧力の変化は今回の温度・湿度の変化が決める。
// 温度・湿度の変化が前回から縮んだ割合で、次の変化を安全側に見積もる（仕様書 第6章 §4）。
// 履歴は内側反復の開始時と、風量を変えて解き直すときに捨てる。
class CouplingChangePredictor {
public:
    // temperatureAlpha: 今回の温度の混合係数。緩和した反復の直後は見積もらない。
    void update(CoupledDelta& delta, double temperatureAlpha) {
        if (havePrevious_ && temperatureAlpha >= 1.0) {
            const double ratio = std::max(shrinkRatio(delta.temperatureChange, temperature_),
                                          shrinkRatio(delta.humidityChange, humidity_));
            delta.nextPressureChange = kSafety * ratio * delta.pressureChange;
            // 温度・湿度自身は、速く縮んでいるときだけ見積りを使う（以後の変化の合計も許容内に収まる）。
            if (ratio <= kMaxShrinkRatio) {
                delta.nextTemperatureChange = kSafety * ratio * delta.temperatureChange;
                delta.nextHumidityChange = kSafety * ratio * delta.humidityChange;
            }
        }
        temperature_ = temperatureAlpha * delta.temperatureChange;
        humidity_ = delta.humidityChange;
        havePrevious_ = true;
    }
    void reset() { havePrevious_ = false; }

private:
    static double shrinkRatio(double current, double previous) {
        if (current == 0.0) return 0.0;
        return previous > 0.0 ? current / previous : std::numeric_limits<double>::infinity();
    }
    static constexpr double kSafety = 3.0;
    static constexpr double kMaxShrinkRatio = 0.1;
    bool havePrevious_ = false;
    double temperature_ = 0.0;
    double humidity_ = 0.0;
};

} // namespace detail
} // namespace simulation
