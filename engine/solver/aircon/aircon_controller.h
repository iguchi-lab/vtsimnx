#pragma once

#include "vtsim_solver.h"
#include "aircon/heating_fan_speed_search.h"
#include "aircon/aircon_onoff.h"
#include "aircon/aircon_operation_mode.h"
#include "aircon/aircon_capacity.h"
#include "aircon/aircon_operating_point.h"
#include "aircon/aircon_timestep_state.h"
#include "aircon/aircon_tolerances.h"
#include "types/aircon_control_state.h"
#include "simulation_runtime_state.h"
#include <cstdint>
#include <limits>
#include <vector>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <memory>
#include <optional>
#include <stdexcept>
#include <sstream>
#include <utility>

#include "acmodel/acmodel.h"

// 前方宣言
class ThermalNetwork;
class VentilationNetwork;
namespace aircon::airflow { class DuctOperatingPoint; }
namespace aircon_test { class TestController; }
namespace aircon::latent { struct LatentProcessResult; }

/**
 * @brief エアコン制御の結果を表す構造体
 */
struct AirconControlResult {
    bool stateChanged;
    bool on;
    std::string logMessage;
};

/**
 * @brief エアコンバリデーションデータを表す構造体
 */
struct AirconValidationData {
    double outdoorTemp;
    double indoorTemp;
    double airconTemp;
    double setTemp;
    // 湿度（絶対湿度）: calc_flag.x が有効な場合に使用（無効時は0でよい）
    double outdoorX = 0.0;
    double indoorX = 0.0;
    // Upstream bound derived from passive discharge-plenum water balances.
    double additionalSupplyXUpperBound = std::numeric_limits<double>::infinity();
};

/**
 * @brief エアコン関連の処理を管理するクラス
 */
class AirconController {
    friend class aircon_test::TestController;

private:
    // エアコンモデルを保存するマップ (エアコンキー -> acmodelインスタンス)
    std::unordered_map<std::string, std::unique_ptr<acmodel::AirconSpec>> airconModels;
    int logVerbosity_ = 1;
    // moist_enthalpy_enabled: 処理熱量を mDot*Δh で評価する
    bool moistEnthalpyEnabled_ = false;

    std::optional<double> humidityStopSetpoint(const VertexProperties& unit,
        const aircon::onoff::OnOffTimingLimits& timing);

    struct RuntimeContext {
        AirconValidationData validData;
        double heatCapacity = 0.0;
        // 処理風量の標準空気換算 ṁ/ρ0 [m3/s]。処理熱量・潜熱・能力・電力の推定はこれで行う。
        // 体積収支では fanFlowRate と同じ値。
        double airFlowRate = 0.0;
        // 処理枝の実風量 q [m3/s]。送風量の制御（目標風量との比較・提案）に使う。
        double fanFlowRate = 0.0;
        OperationMode operationMode = OperationMode::Cooling;
    };

    // 出力用：エアコンキー順キャッシュ（全 type=aircon。COPモデル有無とは独立）
    mutable bool airconKeysCacheInitialized_ = false;
    mutable std::vector<std::string> airconKeysOrdered_;
    // Same order as airconKeysOrdered_. Never retain references into a graph.
    struct UnitBinding {
        std::optional<Vertex> unit;
        std::optional<Vertex> room;
    };
    mutable std::vector<UnitBinding> bindings_;
    mutable const ThermalNetwork* boundNetwork_ = nullptr;
    mutable std::uint64_t boundRevision_ = 0;
    template<class Network, class Visit>
    void forEachUnit(Network& network, Visit visit) const;
    Vertex unitVertex(const ThermalNetwork& network, std::size_t index) const;
    const VertexProperties& controlRoom(const ThermalNetwork& network, std::size_t index,
                                        const std::string& key) const;

    aircon::AirconTimestepSearches timestep_;
    aircon::AirconAttemptWarmState warm_;
    simulation::detail::CoupledNetworkRuntimeState attemptStateBuffer_;
    std::optional<aircon::HumidityCandidateSnapshot> airflowCandidateSnapshot_;
    void captureAirflowCandidate(ThermalNetwork& thermal, VentilationNetwork& ventilation,
                                const std::string& key, double ratio);

    aircon::operating_point::CoolingRequest coolingRequest(
        ThermalNetwork& thermal, const VertexProperties& node, bool temperatureDemand,
        bool numericalTrial, bool mayCool, bool blocked, const FlowRateMap* flows,
        double restartBandFloorK = aircon::onoff::kRestartBandK) const;

    // 外側連成の forceMinTwo 判定用（ON/OFF・mode 署名）は warm_ に置く。

    /**
     * @brief エアコンの基本データをバリデーションして取得する
     * @throws std::runtime_error 必要なデータが見つからない場合
     */
    AirconValidationData validateAirconData(const std::string& airconKey,
                                            ThermalNetwork& thermalNetwork,
                                            const VertexProperties& nodeProps) const;

    RuntimeContext prepareRuntimeContext(const std::string& airconKey,
                                         ThermalNetwork& thermalNetwork,
                                         const VertexProperties& nodeProps,
                                         const FlowRateMap& flowRates) const;

    aircon::latent::LatentProcessResult evaluateLoads(const RuntimeContext& context,
                                                      const VertexProperties& unit) const;

    struct CapacityCandidate;
    std::vector<CapacityCandidate> collectCapacityCandidates(
        ThermalNetwork& network, const SimulationConstants& constants,
        const FlowRateMap& flows, std::size_t& runningUnits) const;

    // controlAllAircons の decide 後処理（ON/OFF 反映・湿度パススルー・proposal）。
    // set_node.calc_t は変更しない（fixed-row 条件を壊さないため）。
    void applyOnOffControlResult(ThermalNetwork& thermalNetwork,
                                 const std::string& airconKey,
                                 VertexProperties& nodeProps,
                                 const AirconControlResult& result,
                                 double humidityAbsTol,
                                 bool& allControlled,
                                 bool* supplyHumidityChanged,
                                 std::vector<AirconStateProposal>* outProposals);

    // humidistat 有効時: 温度 ON/OFF 結果を冷却要求で上書きし、min_process フラグも更新する。
    void applyHumidistatOnOffOverride(ThermalNetwork& thermalNetwork,
                                      const std::string& airconKey,
                                      const VertexProperties& nodeProps,
                                      AirconControlResult& result,
                                      double currentTemp,
                                      double targetTemp,
                                      double configuredRestartFloorK,
                                      const FlowRateMap* flowRates,
                                      bool& overcool, bool& minimum);

    // 通常機種: min_process フラグ更新と（非 DUCT の）required_heat_w 上書き。
    void finalizeOrdinaryMinProcess(VertexProperties& nodeProps,
                                    const aircon::onoff::OnOffPolicy& policy,
                                    const aircon::onoff::MinProcessPlan& plan,
                                    bool useRequiredHeat,
                                    bool decidedOn,
                                    bool humidityControlEnabled) const;

    /** 1台分の電力[W]とCOPを推定する。logDetail が true のときのみ WARN と詳細1行を出力。失敗時は例外。 */
    std::pair<double, double> estimatePowerAndCOPForAircon(const std::string& airconKey,
                                                           ThermalNetwork& thermalNetwork,
                                                           const VertexProperties& nodeProps,
                                                           const FlowRateMap& flowRates,
                                                           std::ostream& logs,
                                                           bool logDetail,
                                                           double* ratedCopEstimateW = nullptr) const;

    // 同じ固定風量のコイル境界精度を能力探索と最終受理に使用する。
    static double supplyBoundaryTolerance(const VertexProperties& unit, double xTol,
                                          bool fixedDuct = false);

    // 吹出湿度の固定境界。割線加速と緩和は現状維持。境界が動いたら true。
    bool applySupplyHumidityBoundary(ThermalNetwork& thermalNetwork,
                                     const std::string& airconKey,
                                     VertexProperties& nodeProps,
                                     const RuntimeContext& context,
                                     const aircon::latent::LatentProcessResult& loads,
                                     double xTol,
                                     std::ostream& logs,
                                     bool* supplyHumidityChanged,
                                     std::vector<AirconStateProposal>* outProposals,
                                     bool ductCapacityLimited);

    // 物理的な機器上限とコイル下限から、判定幅を含めて収まる探索目標を求める。
    std::optional<double> capacitySearchTarget(
        const VertexProperties& unit, const CapacityCandidate& candidate,
        std::optional<double> rating, std::string* source) const;

    // 湿度優先の過冷却はさみ打ち。能力評価の前に呼ぶ。再求解が必要なら true。
    bool advanceHumidityOvercoolSearch(const std::string& airconKey,
                                       VertexProperties& nodeProps,
                                       const RuntimeContext& context,
                                       std::ostream& logs,
                                       std::vector<AirconStateProposal>* outProposals);

    enum class CapacityUnitOutcome { Unchanged, Adjusted, FlowBoosted };
    enum class HumidityRecoveryOutcome { Unchanged, SettledToHumidistat, BracketMoved };

    struct CapacityPass {
        ThermalNetwork& thermalNetwork;
        const SimulationConstants& constants;
        VentilationNetwork& ventNetwork;
        bool serialized;
        std::size_t runningUnits;
        std::string& activeKey;
        std::ostream& logs;
        std::vector<AirconStateProposal>* proposals;

        bool defer(const std::string& key, bool humidity) const {
            return !activeKey.empty() && (humidity || key != activeKey);
        }
    };

    bool advanceFleet(const CapacityPass& pass, const std::vector<CapacityCandidate>& candidates);

    CapacityUnitOutcome advanceCapacityLimitSearch(
        const CapacityPass& pass, const CapacityCandidate& candidate,
        VertexProperties& nodeProps, std::optional<double>& pendingRecovery);

    // 湿度機の余裕能力回復。最初の 1 台だけ。合格条件は現状維持。
    HumidityRecoveryOutcome recoverHumiditySpareCapacity(
        const CapacityCandidate& candidate, VertexProperties& nodeProps,
        double maxHeatCapacity,
        std::ostream& logs,
        std::vector<AirconStateProposal>* outProposals);

public:
    // === モデル管理 ===
    void initializeModels(ThermalNetwork& thermalNetwork, std::ostream& logs, int logVerbosity);
    void setMoistEnthalpyEnabled(bool enabled) { moistEnthalpyEnabled_ = enabled; }
    bool beginCoolingFanBisection(const std::string& key) {
        auto& search = timestep_.fanSpeedFixedPoint[key];
        search.beginBisection();
        return search.nearRoot();
    }
    bool hasCapacityFlowBoost() const { return !timestep_.capacityFlowBoost.empty(); }
    bool moistEnthalpyEnabled() const { return moistEnthalpyEnabled_; }
    // 時間段階の再試行で巻き戻す状態の置き場（中身は呼び出し側が毎回書き換える）。
    simulation::detail::CoupledNetworkRuntimeState& attemptStateBuffer() { return attemptStateBuffer_; }
    acmodel::AirconSpec* getModel(const std::string& airconKey) const;
    ~AirconController();

    // === 計算関数 ===
    // エアコンの処理熱量（顕熱）を計算する。
    // - 暖房/冷房どちらでも「処理熱量は +W（大きさ）」として扱う（COP推定/能力チェック用）
    // - mode は "heating" / "cooling"（prepareRuntimeContext が決める）
    // - 質量流量は移流と同じ ṁ = ρ0·q·(処理枝の advection_density_ratio)
    double calculateHeatCapacity(ThermalNetwork& thermalNetwork,
                                 const std::string& mode,
                                 const std::string& inNode,
                                 const std::string& airconNode,
                                 const FlowRateMap& flowRates) const;

    // 符号付き処理熱量 [W]（暖房正・冷房負）。ON/OFF の必要負荷判定用。
    // モード逆向きも 0 に丸めない。moistEnthalpyEnabled_ に従い顕熱 or エンタルピー。
    double calculateSignedProcessedHeat(ThermalNetwork& thermalNetwork,
                                        const std::string& inNode,
                                        const std::string& airconNode,
                                        const FlowRateMap& flowRates) const;

    // === 制御関数 ===
    // ON/OFF は温度バンドまたは負荷デッドバンド（約 1 W）のみ。
    // 最低能力ホールドは controlAllAircons 側で Qreq 上書き・風量下限に使う。
    template<typename NodeType>
    AirconControlResult controlAircon(const NodeType& nodeProps, double currentTemp,
                                      double targetTemp, double tolerance, [[maybe_unused]] std::ostream& logs,
                                      bool useRequiredHeat = false,
                                      double requiredHeatW = 0.0,
                                      double loadDeadbandW = 1.0,
                                      double restartBandFloorK = aircon::onoff::kRestartBandK) const {
        AirconControlResult result{false, nodeProps.on, ""};
        const std::string targetName = nodeProps.set_node.empty() ? nodeProps.key : nodeProps.set_node;
        if (nodeProps.current_mode == AirconRequestedMode::Off) {
            if (nodeProps.on) {
                result.stateChanged = true;
                result.on = false;
            }
            std::ostringstream oss;
            oss << "　" << targetName << " エアコン: モードOFFのため制御対象外"
                << " (現在 " << currentTemp << "°C, 目標 " << targetTemp << "°C)";
            result.logMessage = oss.str();
            return result;
        }

        const auto decision = aircon::onoff::decide(
            nodeProps.current_mode, nodeProps.on, currentTemp, targetTemp, tolerance,
            useRequiredHeat, requiredHeatW, loadDeadbandW, restartBandFloorK);
        result.on = decision.shouldBeOn;
        result.stateChanged = decision.shouldBeOn != nodeProps.on;
        result.logMessage = aircon::onoff::formatLog(
            targetName, nodeProps.on, decision.shouldBeOn, targetTemp, decision.detail);
        return result;
    }

    bool controlAllAircons(ThermalNetwork& thermalNetwork,
                           double tolerance,
                           std::ostream& logFile,
                           bool* supplyHumidityChanged = nullptr,
                           double humidityAbsTol = aircon::tol::kSupplyX,
                           std::vector<AirconStateProposal>* outProposals = nullptr,
                           const FlowRateMap* flowRates = nullptr,
                           double restartBandFloorK = aircon::onoff::kRestartBandK,
                           std::optional<double> heatingRestartBandK = std::nullopt,
                           const aircon::onoff::OnOffTimingLimits& onOffTiming =
                               aircon::onoff::OnOffTimingLimits{},
                           bool provisionalSwitch = false,
                           bool allowFanOnly = false);

    void beginOnOffDurationTimestep(const ThermalNetwork& thermalNetwork);
    void endOnOffDurationTimestep(const ThermalNetwork& thermalNetwork);

    // 湿度ソルバ実行前に空調ノードの吹出湿度境界を整える（外側再計算は要求しない）。
    // calc_x=false の空調を current_x=0 のまま解くと還気循環が室内を乾燥させるため、
    // OFF / 未初期化時は吸込湿度へ同期する。ON で既に supplyX がある場合は維持する。
    void syncHumidityBoundariesBeforeSolve(ThermalNetwork& thermalNetwork) const;
    FlowRateMap collectProcessFlows(const ThermalNetwork& thermal,
                                    const VentilationNetwork& ventilation) const;
    void prepareAirflowForSolve(ThermalNetwork& thermalNetwork,
                                VentilationNetwork& ventNetwork);

    // Acceptance guard: never convert an unresolved capacity constraint into ok.
    bool checkAcceptedState(ThermalNetwork& thermalNetwork, const FlowRateMap& flowRates,
                            std::optional<double> humidityAbsTol, std::ostream& logs) const;

    // Advance a finite airflow search only from a physically accepted state.
    // true requests a new complete coupled solve from the same timestep inventory.
    bool advanceHumidityAirflowSearch(ThermalNetwork& thermal, VentilationNetwork& ventilation,
                                      const FlowRateMap& flows, std::ostream& logs,
                                      const aircon::onoff::OnOffTimingLimits& timing = {});
    // Reject a domain-invalid or coupling-budget-exhausted speculative point.
    // Initial/final-point failures and individual solver errors remain errors;
    // a discarded trial is unavailable, not evidence of physical infeasibility.
    bool rejectHumidityAirflowCandidate(ThermalNetwork& thermal, VentilationNetwork& ventilation,
                                        std::ostream& logs, const std::string& detail,
                                        const aircon::onoff::OnOffTimingLimits& timing = {});

    // Mixing moist reverse flow into cold supply can require condensation in
    // a plenum. This model has no plenum condensate/latent-heat sink; reject
    // that operating point rather than silently deleting its excess water.
    std::string invalidCoolingOutlet(ThermalNetwork& thermal, const FlowRateMap& flows) const;

    bool checkAndAdjustCapacity(ThermalNetwork& thermalNetwork, VentilationNetwork& ventNetwork,
                                const SimulationConstants& constants,
                                const FlowRateMap& flowRates,
                                std::ostream& logFile,
                                bool* supplyHumidityChanged = nullptr,
                                double humidityAbsTol = aircon::tol::kSupplyX,
                                std::vector<AirconStateProposal>* outProposals = nullptr,
                                bool ductCapacityLimited = false,
                                aircon::airflow::DuctOperatingPoint* point = nullptr);

    // DUCT_CENTRAL 用: 処理熱量に応じて送風量を補正する。
    // - 基準熱量=0 -> vol_zero（既定 0）
    // - min_process 運転中（同符号で 0 < |基準熱量| <= 1.2 * min_process、
    //   またはステップ内ホールド中の正の負荷）
    //   -> V_inner.dsgn * min_process/Q.rtd。未指定時は Q.rtd（無ければ Q.max）の 10%。
    //   逆符号・ほぼ零ではホールドしない。一度入ったらその時間ステップの終わりまで出ない。
    // - それ以外は V_inner.dsgn * clamp(基準熱量/Q.rtd, 0, 1)
    // - 能力制限中・要求設定未達は Q_max
    // - 設定維持中は |required_heat_w|（無いときは Q_max。計測コイル熱では 0 へ縮小する）
    // 還気と吹出の fixed_flow を同じ風量・同じ循環向きに更新する。
    // 変更が入った場合は true（外側ループで再計算要求）。
    bool checkAndAdjustDuctCentralAirflow(ThermalNetwork& thermalNetwork,
                                          VentilationNetwork& ventNetwork,
                                          const FlowRateMap& flowRates,
                                          std::ostream& logs,
                                          std::vector<AirconStateProposal>* outProposals = nullptr,
                                          aircon::airflow::HeatingFanSpeedSearch* search = nullptr);

    // === データ収集・ログ ===
    const std::vector<std::string>& getAirconKeys() const;

    struct HeatOutputs {
        std::vector<double> sensible, latent, reheat;
    };
    struct RoomOutputs {
        std::vector<double> relativeHumidity, humidityUnmet, temperatureUnmet;
    };

    // 時系列出力時のみ、ゼロに戻した列を記録する。
    struct OutputTrace {
        std::ostream* logs;
        long stepIndex;
    };
private:
    template<class Read>
    void forEachOutputUnit(const std::vector<std::string>& keys, ThermalNetwork& network, Read read,
                           OutputTrace trace = {}, const char* fields = "") const;
public:
    HeatOutputs collectHeatOutputs(ThermalNetwork& network, const FlowRateMap& flows, OutputTrace trace = {}) const;
    RoomOutputs collectRoomOutputs(ThermalNetwork& network, OutputTrace trace = {}) const;

    // 未知のキーは nullopt。従来の collectAirconDataValues ではゼロ列へ戻す。
    std::optional<std::vector<double>> tryCollectAirconDataValues(
        ThermalNetwork& network, const FlowRateMap& flows, const std::string& key) const;

    std::vector<double> collectAirconDataValues(ThermalNetwork& thermalNetwork,
                                                const FlowRateMap& flowRates,
                                                const std::string& dataType) const;

    struct PowerOutputs {
        std::vector<double> powerW, cop;
        // 原典式が無効で定格COPから推定した圧縮機電力[W]。該当しない機器は 0。
        std::vector<double> ratedCopEstimateW;
    };

    PowerOutputs collectPowerOutputs(ThermalNetwork& network, const FlowRateMap& flows,
                                     std::ostream& logs) const;

private:
    PowerOutputs evaluatePowerOutputs(ThermalNetwork& network, const FlowRateMap& flows,
                                      std::ostream& logs, bool logDetail) const;

public:
    std::vector<double> calculatePowerValues(ThermalNetwork& thermalNetwork,
                                             const FlowRateMap& flowRates,
                                             std::ostream& logFile) const;

    std::vector<double> calculateCOPValues(ThermalNetwork& thermalNetwork,
                                           const FlowRateMap& flowRates,
                                           std::ostream& logFile) const;

    // === 設定 ===
    /** predictStart: 個別空調のスケジュール起動で、前時刻の室温が設定を満たしていれば OFF から解き始める */
    void applyPreset(ThermalNetwork& thermalNetwork, std::ostream& logFile,
                     bool predictStart = false, std::uint32_t minOffTimesteps = 0);

    /** 能力超過時の二分探索 bracket をクリア（タイムステップ先頭で呼ぶ） */
    void resetTimestepControlSearches() {
        timestep_.clearTimestep();
        airflowCandidateSnapshot_.reset();
    }

    const auto& humidityAirflowWarmRatios() const { return warm_.humidityAirflowWarmRatio; }
    void restoreHumidityAirflowWarmRatios(std::unordered_map<std::string, double> ratios) {
        warm_.humidityAirflowWarmRatio = std::move(ratios);
    }
    void captureAttemptWarmState(aircon::AirconAttemptWarmState& out) const { out = warm_; }
    void restoreAttemptWarmState(aircon::AirconAttemptWarmState state) { warm_ = std::move(state); }

    /** 空調署名ウォームスタート状態をクリア（モデル再初期化時） */
    void clearCouplingWarmStart();
    /** 現署名を記録（タイムステップ終了時） */
    void observeAirconStateSignature(std::uint64_t sig);
    /** 初回または署名変化時は true（内側連成の最低2回を要求） */
    bool shouldForceMinTwoCouplingIters(std::uint64_t currentSig) const;
};


