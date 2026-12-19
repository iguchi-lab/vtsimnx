#pragma once

#include "../../vtsim_solver.h"
#include "core/thermal/thermal_direct_response.h"
#include "core/thermal/thermal_moist_air.h"
#include "core/thermal/thermal_linear_utils.h"
#include "core/thermal/heat_calculation.h"
#include "utils/utils.h"
#include "../../network/thermal_network.h"

#include <eigen3/Eigen/Sparse>
#include <eigen3/Eigen/SparseLU>
#include <eigen3/Eigen/SparseCholesky>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <memory>
#include <new>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ThermalSolverLinearDirect::detail {

struct TopologyCache {
    bool preferCondensation = false;
    const Graph* graphPtr = nullptr;
    size_t numVertices = 0;
    size_t numEdges = 0;
    // ThermalNetwork::buildFromData で増える。ポインタ不変・頂点数一致でも再構築を検知する。
    std::uint64_t topologyRevision = 0;

    std::vector<std::vector<Edge>> incidentEdges;
    std::vector<std::vector<Vertex>> airconBySetVertex;
    std::vector<Vertex> airconSetVertex;

    std::vector<Edge> advectionEdges;
    std::vector<Edge> responseEdges;
    std::vector<Vertex> airconVertices;
    std::vector<Vertex> coeffRelevantAirconVertices;
    std::vector<Vertex> coeffRelevantSetVertices;
    // 係数署名の enable 部分（#234）。移流以外の枝を署名と同じ順に並べ、
    // 枝の両端と種別は構築時に一度だけハッシュする。毎回は enable のビットだけ読む。
    std::vector<Edge> enableSigEdges;
    std::uint64_t enableSigStatic = 0;
    // 湿りエンタルピー署名で x を読む空気節点（空気 capacity 枝の空気側、枝の順）。
    std::vector<Vertex> moistCapacityAirVertices;
    // With no thermal storage edge, a transient air volume still stores
    // water vapour. Its net heat input is previousW - slope * T.
    struct VapourStorage {
        double slope = 0.;
        double previousW = 0.;
    };
    std::vector<Vertex> vapourOnlyVertices;
    std::vector<VapourStorage> vapourOnly;
    std::vector<std::pair<Vertex, Edge>> dedicatedAirEdges;

    std::vector<std::string> nodeNames;
    std::vector<int> vertexToParameterIndex;
    std::vector<Vertex> parameterIndexToVertex;
    std::vector<std::vector<int>> rowColsPattern;

    using RowIndexMap = thermal_linear_utils::RowIndexMap;
    std::vector<RowIndexMap> rowIndexMaps;

    // --- b(右辺)だけ更新するための前計算（行列再利用時だけ作り直す） ---
    struct KnownTerm {
        Vertex v = std::numeric_limits<Vertex>::max(); // known vertex (non-calc_t)
        double coeff = 0.0;                            // b -= coeff * T_known
    };
    struct HeatGenTerm {
        Edge e{};
        double sign = 0.0; // b += sign * current_heat_generation
    };
    struct ResponseHistTerm {
        Edge e{};
        bool isSrc = true;  // true: src-side history, false: tgt-side history
        double factor = 1.0;
    };
    std::vector<std::vector<KnownTerm>> knownTermsByRow;
    std::vector<std::vector<HeatGenTerm>> heatGenByRow;
    std::vector<std::vector<ResponseHistTerm>> responseHistByRow;
    std::vector<Vertex> fixedRowAirconVertex; // [row] -> aircon vertex providing set temp (or max if not fixed)
    // 湿りエンタルピーの温度非依存 RHS（b += value）
    struct ConstRhsTerm {
        double value = 0.0;
    };
    std::vector<std::vector<ConstRhsTerm>> moistConstRhsByRow;
    std::uint64_t rhsCoeffSig = 0;

    // 湿り空気エンタルピー組立（solve 入口で network / constants から同期）
    thermal_moist_air::MoistAssembleContext moist;

    bool initialized = false;
};

// An operating unit holds the setpoint row. Its outlet row carries the
// entire room equation, including scheduled and phase-change sources.
inline Vertex balanceVertex(const Graph& graph, const TopologyCache& topo, Vertex v) {
    if (graph[v].getTypeCode() == VertexProperties::TypeCode::Aircon && graph[v].on) {
        const Vertex room = topo.airconSetVertex[static_cast<size_t>(v)];
        if (room != std::numeric_limits<Vertex>::max()) return room;
    }
    return v;
}

// 移流・空調・湿り容量に触れない行（壁体内部など）の組立を省くための控え。
// これらの行の係数は枝の enable だけで決まるので、enable が同じ間は A をそのまま残し、
// 右辺だけを通常の組立と同じ順序で計算し直す（結果はビット単位で一致する）。
struct ConstantRowPlan {
    struct RhsTerm {
        enum class Kind : std::uint8_t { KnownTemperature, HeatGeneration, ResponseSrc, ResponseTgt };
        Kind kind = Kind::KnownTemperature;
        double coeff = 0.0;  // KnownTemperature: A の係数、HeatGeneration: 符号
        Vertex vertex = 0;
        Edge edge{};
    };
    bool valid = false;
    std::uint64_t enableSig = 0;
    bool moistEnabled = false;
    std::vector<std::uint8_t> isConstant;  // [row]
    std::vector<double> diagonal;          // [row] 一定の行の、その節点自身の温度の係数
    std::vector<std::size_t> termBegin;    // [row] -> rhsTerms の開始位置（長さ n+1）
    std::vector<RhsTerm> rhsTerms;

    // 熱収支の確認用。グラフの枝の順に、単純な熱伝導枝は係数と両端だけを持ち、
    // それ以外（移流・発熱・応答・湿り容量）は edge を毎回評価する。無効な枝は含めない。
    struct BalanceEdge {
        double conductance = 0.0;
        std::uint32_t source = 0;
        std::uint32_t target = 0;
        bool plainConduction = false;
        Edge edge{};
    };
    std::vector<BalanceEdge> balanceEdges;

    bool matches(std::size_t rows, std::uint64_t sig, bool moist) const {
        return valid && isConstant.size() == rows && enableSig == sig && moistEnabled == moist;
    }
};

struct LinearSystem {
    std::vector<std::vector<double>> A;
    std::vector<double> b;
    std::vector<std::vector<int>> colIndices;
    std::vector<bool> unconstrainedRows;
    ConstantRowPlan constantRows;
    size_t nnz = 0;
    std::uint64_t patternHash = 0;  // colIndices のハッシュ（initWithPattern で確定）

    void initWithPattern(const std::vector<std::vector<int>>& rowColsPattern) {
        const size_t n = rowColsPattern.size();
        A.resize(n);
        b.assign(n, 0.0);
        colIndices = rowColsPattern;
        for (size_t i = 0; i < n; ++i) A[i].assign(colIndices[i].size(), 0.0);
        constantRows = ConstantRowPlan{};
        updatePatternHash();
    }

    void updatePatternHash() {
        nnz = 0;
        patternHash = 0;
        for (size_t i = 0; i < colIndices.size(); ++i) {
            nnz += colIndices[i].size();
            for (int col : colIndices[i]) {
                patternHash = thermal_linear_utils::fnv1a64_update(
                    patternHash, (static_cast<std::uint64_t>(i) << 32) ^ static_cast<std::uint64_t>(col));
            }
        }
    }

    inline void addCoefficientLocal(size_t row, int localIdx, double value) {
        if (std::abs(value) >= 1e-15 && localIdx >= 0) A[row][static_cast<size_t>(localIdx)] += value;
    }
};

struct SparseLUCache {
    bool analyzed = false;
    /** Eigen::SparseLU に analyzePattern 済みか（KLU 専用 analyze とは別） */
    bool eigenAnalyzed = false;
    int n = 0;
    size_t nnz = 0;
    std::uint64_t patternHash = 0;
    bool factorized = false;
    std::uint64_t valueHash = 0;
    std::uint64_t coeffSig = 0;
    Eigen::SparseMatrix<double> A;
    std::vector<std::vector<int>> valuePtrIndexByRow; // system.colIndices と同型
    Eigen::SparseLU<Eigen::SparseMatrix<double>> solver;
    // Woodbury: LU は valuesAtFactorize の係数行列のまま。A は最新係数。
    std::vector<double> valuesAtFactorize;
    bool woodburyActive = false;
};

struct SparseCholeskyCache {
    bool analyzed = false;
    int n = 0;
    size_t nnz = 0;
    std::uint64_t patternHash = 0;
    bool factorized = false;
    std::uint64_t valueHash = 0;
    bool patternSymmetric = false;
    Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> llt;
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
};

struct DirectTStats {
    std::uint64_t calls = 0;
    std::uint64_t coeffSigChanged = 0;
    std::uint64_t coeffSigFlowChanged = 0;
    std::uint64_t coeffSigAirconOnChanged = 0;
    std::uint64_t coeffSigSetNodeChanged = 0;
    std::uint64_t reuseMissNotAnalyzed = 0;
    std::uint64_t reuseMissNoFactorized = 0;
    std::uint64_t reuseMissSizeMismatch = 0;
    std::uint64_t reuseMissCoeffSigMismatch = 0;
    std::uint64_t topoRebuild = 0;
    std::uint64_t rhsPrecomputeRebuild = 0;
    std::uint64_t rhsOnlyBuild = 0;
    std::uint64_t fullBuild = 0;
    std::uint64_t patternRebuild = 0;
    std::uint64_t luFactorize = 0;
    std::uint64_t cholFactorize = 0;
    std::uint64_t solveCached = 0;
    std::uint64_t solveFull = 0;
    std::uint64_t solveWoodbury = 0;
    std::uint64_t woodburyFallback = 0;
    std::uint64_t rhsSolutionReuse = 0;
    std::uint64_t postprocessReuse = 0;
};

struct CoeffSignatureBreakdown {
    std::uint64_t flowSig = 0;
    std::uint64_t airconOnSig = 0;
    std::uint64_t setNodeActiveSig = 0;
    std::uint64_t enableSig = 0;
    std::uint64_t humidityXSig = 0; // moist enthalpy: current_x / x_n

    std::uint64_t combined() const {
        std::uint64_t h = 0;
        h = thermal_linear_utils::fnv1a64_update(h, flowSig);
        h = thermal_linear_utils::fnv1a64_update(h, airconOnSig);
        h = thermal_linear_utils::fnv1a64_update(h, setNodeActiveSig);
        h = thermal_linear_utils::fnv1a64_update(h, enableSig);
        h = thermal_linear_utils::fnv1a64_update(h, humidityXSig);
        return h;
    }
};

struct CachedSolutionReuse {
    bool valid = false;
    const Graph* graphPtr = nullptr;
    size_t n = 0;
    std::uint64_t coeffSig = 0;
    std::uint64_t rhsHash = 0;
    std::vector<double> temperatures;
    std::string method;
};

struct CachedPostprocessReuse {
    bool valid = false;
    const Graph* graphPtr = nullptr;
    size_t n = 0;
    std::uint64_t coeffSig = 0;
    std::uint64_t rhsHash = 0;
    bool converged = false;
    double rmse = 0.0;
    double maxBalance = 0.0;
    std::string method;
};

#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
#include <klu.h>
struct KluCache {
    bool analyzed = false;
    bool factorized = false;
    bool refactored = false;  // numeric が klu_refactor（前回のピボット順）によるもの
    int n = 0;
    size_t nnz = 0;
    std::uint64_t patternHash = 0;
    std::uint64_t valueHash = 0;
    klu_symbolic* symbolic = nullptr;
    klu_numeric* numeric = nullptr;
    klu_common common{};
};
#endif

// DirectT の LU/トポロジ/統計/再利用キャッシュをまとめた実行コンテキスト。
// プロセス既定インスタンスは defaultDirectTContext()。並列化時は呼び出し側で個別に保持する。
class ThermalSchur;
struct DryWallCache;
struct DryAssembly;

struct DirectTSolverContext {
    std::shared_ptr<ThermalSchur> schur;
    // Separate from the full thermal solver: no advection in the predictor's wall block.
    std::shared_ptr<DryWallCache> dryWallCache;
    std::shared_ptr<DryAssembly> dryAssembly;
    bool condensedMode = false;
    TopologyCache topology;
    SparseLUCache sparseLu;
    SparseCholeskyCache chol;
#if defined(VTSIMNX_USE_KLU) && (VTSIMNX_USE_KLU)
    KluCache klu;
#endif
    DirectTStats stats;
    std::uint64_t lastCoeffSig = 0;
    CoeffSignatureBreakdown lastCoeffSigBreakdown;
    CachedSolutionReuse solutionReuse;
    CachedPostprocessReuse postprocessReuse;
    LinearSystem system;
    size_t systemN = 0;
    const Graph* systemGraphPtr = nullptr;
    std::vector<double> temperaturesBuffer;
    std::vector<double> unconstrainedTemperatureReference;
    const Graph* temperatureReferenceGraph = nullptr;
    Eigen::VectorXd rhsBuffer;
    std::uint64_t cachedResidualCheckCounter = 0;
    int luBackendState = -1; // -1: unresolved, 0: Eigen, 1: KLU

    DirectTSolverContext() = default;
    ~DirectTSolverContext();
    DirectTSolverContext(const DirectTSolverContext&) = delete;
    DirectTSolverContext& operator=(const DirectTSolverContext&) = delete;

    void reset();
    // change に応じて、もう使えないキャッシュだけを捨てる（トポロジは残す）。
    void invalidateFor(ThermalChange change);
};

DirectTSolverContext& defaultDirectTContext();
void ensureThermalTopology(ThermalNetwork& network, DirectTSolverContext& ctx);

// --- split implementation functions ---
void rebuildTopologyCache(ThermalNetwork& network, const Graph& graph, size_t curV, size_t curE, TopologyCache& topo);

CoeffSignatureBreakdown computeCoeffSignatureBreakdown(const Graph& graph, const TopologyCache& topo);
void fillFixedRowAirconVertex(const Graph& graph, TopologyCache& topo);
void rebuildRhsPrecomputeForCoeffSig(const Graph& graph, TopologyCache& topo, std::uint64_t coeffSig);
void buildRhsOnlyAbsoluteFast(const Graph& graph, const TopologyCache& topo, std::vector<double>& bOut);

// enableSig は computeCoeffSignatureBreakdown の enableSig（移流以外の枝の有効・無効）。
void buildLinearSystemAbsoluteFast(const Graph& graph, const TopologyCache& topo, std::uint64_t enableSig,
                                   LinearSystem& system);

bool solveSparseDirect(DirectTSolverContext& ctx,
                      const LinearSystem& system,
                      std::vector<double>& x,
                      double tolerance,
                      std::ostream& logFile,
                      std::string& methodLabel);

bool solveWithCachedFactorization(DirectTSolverContext& ctx,
                                 const Eigen::VectorXd& b,
                                 std::vector<double>& x,
                                 double tolerance,
                                 std::ostream& logFile,
                                 std::string& methodLabel);

/** flow/enable/湿度以外が変わらず aircon ON/OFF または設定行だけが変わるか。 */
bool isAirconSetOnlyCoeffSigChange(const CoeffSignatureBreakdown& prev,
                                   const CoeffSignatureBreakdown& cur);

/** 分析済み疎行列に LinearSystem の係数だけを流し込む（パターン不変）。 */
bool syncSparseMatrixValuesFromSystem(SparseLUCache& sparseLu, const LinearSystem& system);

void captureSparseLuValuesAtFactorize(SparseLUCache& sparseLu);

/** 空調行切替の Woodbury 用に、既存の疎行列から LU 基準を遅延構築する。 */
bool ensureLuFactorizeBaseForWoodbury(DirectTSolverContext& ctx, std::ostream& logFile);

/**
 * キャッシュ LU（基準係数）に対し A = A0 + 低ランク更新を Woodbury で解く。
 * woodburyActive でない場合は通常の LU solve にフォールバックする。
 */
bool solveSparseLuWoodbury(DirectTSolverContext& ctx,
                           const LinearSystem& system,
                           const Eigen::VectorXd& b,
                           Eigen::VectorXd& sol,
                           double tolerance,
                           std::ostream& logFile,
                           const std::string& scope,
                           std::string& methodLabel);

void resetOptionalDirectSolverCaches(DirectTSolverContext& ctx);

// 採用状態の検査（validateCurrentState）で渡す。null なら通常の熱計算として
// RMSE ≤ thermal_balance で収束を判定する。非 null なら温度欠損で合否を決める。
struct AcceptanceDefect {
    double toleranceK = 0.0; // 入力: 連成の温度許容 [K]
    double defectK = 0.0;    // 出力: 最大の温度欠損 [K]
    const ConstantRowPlan* constantRows = nullptr; // 現在の枝の有効・無効に合う控え（あれば）
};

// storeBreakdown=false: 熱収支（rmse/max）と required_heat_w だけを求め、edge の出力用内訳
// （heat_rate / current_q_*）は更新しない。内訳は採用状態の validateCurrentState
// （acceptance 非 null。常に storeBreakdown=true として扱う）で一度だけ確定する。
// balancePlan は、現在の枝の有効・無効に対応する控えがあるときだけ渡す（内訳を更新しない場合に使う）。
void postprocessAndReport(ThermalNetwork& network,
                          Graph& graph,
                          const TopologyCache& topo,
                          size_t curV,
                          size_t n,
                          const SimulationConstants& constants,
                          const std::string& method,
                          std::ostream& logFile,
                          std::chrono::high_resolution_clock::time_point startTime,
                          DirectTStats& stats,
                          AcceptanceDefect* acceptance = nullptr,
                          bool storeBreakdown = true,
                          const ConstantRowPlan* balancePlan = nullptr);

// 採用状態の熱収支を対角係数で正規化した温度欠損 [K] の最大。
// balance は固定温度行の残差を空調側へ移した後の熱収支ベクトル。
double maxNormalizedTemperatureDefectK(const Graph& graph,
                                       const TopologyCache& topo,
                                       const std::vector<double>& balance,
                                       const ConstantRowPlan* constantRows = nullptr);

} // namespace ThermalSolverLinearDirect::detail


