#include "core/thermal/thermal_direct_internal.h"

namespace ThermalSolverLinearDirect::detail {

namespace {

void resetSparseLuCache(SparseLUCache& cache) {
    cache.analyzed = false;
    cache.factorized = false;
    cache.n = 0;
    cache.nnz = 0;
    cache.patternHash = 0;
    cache.valueHash = 0;
    cache.coeffSig = 0;
    cache.valuePtrIndexByRow.clear();
    cache.A.resize(0, 0);
    cache.solver.~SparseLU();
    new (&cache.solver) Eigen::SparseLU<Eigen::SparseMatrix<double>>();
}

void resetCholCache(SparseCholeskyCache& cache) {
    cache.analyzed = false;
    cache.factor = SparseCholeskyCache::Factor::None;
    cache.n = 0;
    cache.nnz = 0;
    cache.patternHash = 0;
    cache.valueHash = 0;
    cache.patternSymmetric = false;
    cache.llt.~SimplicialLLT();
    new (&cache.llt) Eigen::SimplicialLLT<Eigen::SparseMatrix<double>>();
    cache.ldlt.~SimplicialLDLT();
    new (&cache.ldlt) Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>>();
}

} // namespace

DirectTSolverContext::~DirectTSolverContext() = default;

void DirectTSolverContext::reset() {
    topology = TopologyCache{};
    resetSparseLuCache(sparseLu);
    resetCholCache(chol);
    stats = DirectTStats{};
    lastCoeffSig = 0;
    lastCoeffSigBreakdown = CoeffSignatureBreakdown{};
    solutionReuse = CachedSolutionReuse{};
    postprocessReuse = CachedPostprocessReuse{};
    system = LinearSystem{};
    schur.reset();
    dryAssembly.reset();
    moistAssembly.reset();
    dryWallCache.reset();
    condensedMode = false;
    systemN = 0;
    systemGraphPtr = nullptr;
    temperaturesBuffer.clear();
    unconstrainedTemperatureReference.clear();
    temperatureReferenceGraph = nullptr;
    rhsBuffer.resize(0);
}

void DirectTSolverContext::invalidateFor(ThermalChange change) {
    // 前回の解・後処理・RHS 前計算は右辺が変わった時点で使えない。
    // 記号解析と LU 因子は残す（因子は行列値のハッシュで照合してから再利用する）。
    solutionReuse = CachedSolutionReuse{};
    postprocessReuse = CachedPostprocessReuse{};
    topology.rhsCoeffSig = 0;
    if (change == ThermalChange::RhsOnly) return;

    sparseLu.factorized = false;
    chol.factor = SparseCholeskyCache::Factor::None;
    lastCoeffSig = 0;
    // Runtime-only AUTO trial: constant rows exclude controlled/advective
    // rows; enableSig and moist mode are checked again before reuse.
    if (change == ThermalChange::AirconValues) return;
    system.constantRows.valid = false;
    if (change == ThermalChange::Values) return;

    sparseLu.analyzed = false;
    chol.analyzed = false;
}

DirectTSolverContext& defaultDirectTContext() {
    static DirectTSolverContext ctx;
    return ctx;
}

} // namespace ThermalSolverLinearDirect::detail
