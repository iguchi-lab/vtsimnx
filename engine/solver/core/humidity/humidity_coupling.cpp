#include "core/humidity/humidity_coupling.h"

#include "aircon/aircon_humidity_control.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace core::humidity {

namespace {
inline size_t idxOf(Vertex v) { return static_cast<size_t>(v); }

// 絶対湿度の許容下限。これ未満は非物理として不合格、[-eps,0) は 0 に丸める。
constexpr double kHumidityNegEpsilon = 1e-12;

void failSolve(SolveStats& stats) {
    stats.converged = false;
    stats.iterations = 0;
    stats.finalRelativeResidual = std::numeric_limits<double>::infinity();
}

bool holdInitialHumidity(const HumidityNetworkTerms& terms, size_t i, double generation) {
    return !(terms.outSum[i] > 0.0) && terms.inflow[i].empty() &&
           terms.moistureLinks[i].empty() && generation == 0.0;
}

bool factorizeHumidityMatrix(HumiditySolverContext& ctx, SolveStats& stats, bool patternSame) {
    if (!patternSame) {
        ctx.solver = std::make_unique<Eigen::SparseLU<Eigen::SparseMatrix<double>>>();
        ctx.solver->analyzePattern(ctx.matrix);
        ++ctx.patternAnalyzes;
        stats.patternAnalyzes = 1;
    }
    ctx.solver->factorize(ctx.matrix);
    if (ctx.solver->info() != Eigen::Success) {
        ctx.analyzed = false;
        ctx.factorized = false;
        failSolve(stats);
        return false;
    }
    ctx.analyzed = true;
    ctx.factorized = true;
    ++ctx.factorizes;
    stats.factorizes = 1;
    return true;
}

bool applyHumiditySolution(HumiditySolverContext& ctx, const Graph& tGraph,
                           const std::vector<Vertex>& updateVertices) {
    const auto& x = ctx.solution;
    const int n = static_cast<int>(updateVertices.size());
    if (ctx.xSolved.size() < static_cast<size_t>(tGraph.vertexCount())) {
        ctx.xSolved.resize(static_cast<size_t>(tGraph.vertexCount()));
    }
    for (int r = 0; r < n; ++r) {
        const double xi = x[r];
        if (!std::isfinite(xi) || xi < -kHumidityNegEpsilon) {
            return false;
        }
        const Vertex v = updateVertices[static_cast<size_t>(r)];
        ctx.xSolved[idxOf(v)] = (xi < 0.0) ? 0.0 : xi;
    }
    return true;
}

bool checkHumidityResidual(HumiditySolverContext& ctx, SolveStats& stats, double tol) {
    const Eigen::VectorXd residual = ctx.matrix * ctx.solution - ctx.rhs;
    const double bNorm = ctx.rhs.norm();
    const double relResidual = (bNorm > 0.0) ? (residual.norm() / bNorm) : residual.norm();
    stats.finalRelativeResidual = relResidual;
    ctx.lastRelativeResidual = relResidual;
    if (!(relResidual <= tol) || !std::isfinite(relResidual)) {
        stats.converged = false;
        return false;
    }
    return true;
}

using FixedHumidity = std::unordered_map<Vertex, double>;

bool fixedXOf(const FixedHumidity* fixedHumidity, Vertex v, double* out) {
    if (!fixedHumidity) return false;
    auto it = fixedHumidity->find(v);
    if (it == fixedHumidity->end()) return false;
    *out = it->second;
    return true;
}

struct MoistureRow {
    double capacity;
    double generation;
};

MoistureRow moistureRow(const Graph& graph, const HumidityNetworkTerms& terms, Vertex v) {
    const auto& node = graph[v];
    const auto it = terms.genByVertex.find(v);
    return {node.effectiveMoistureCapacity(),
            it == terms.genByVertex.end() ? 0.0 : it->second};
}

template<class AddColumn>
bool assembleAlgebraicRow(const HumidityNetworkTerms& terms, const FixedHumidity* fixedHumidity,
                          Vertex v, int r, std::vector<Eigen::Triplet<double>>& trips,
                          Eigen::VectorXd& b, AddColumn addColumn) {
    double rhs = 0.;
    if (!fixedXOf(fixedHumidity, v, &rhs)) {
        const auto mix = terms.boundaryMix.find(v);
        if (mix == terms.boundaryMix.end()) return false;
        for (const auto& [from, weight] : mix->second)
            addColumn(r, from, -weight, rhs);
    }
    trips.emplace_back(r, r, 1.);
    b[r] = rhs;
    return true;
}

// Reuse symbolic analysis only for the same ordered rows and structural
// entries, including explicit zeros. Compare the assembled coefficients
// themselves so boundary values that affect only b can reuse the factors.
bool sameStructure(const std::vector<Eigen::Triplet<double>>& a,
                   const std::vector<Eigen::Triplet<double>>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const auto& x, const auto& y) {
        return x.row()==y.row() && x.col()==y.col();
    });
}
} // namespace

bool HumiditySolverContext::prepareRowIndex(const std::vector<Vertex>& rows, std::size_t vertexCount) {
    if (rowByVertex.size() != vertexCount) rowByVertex.assign(vertexCount, -1);
    else {
        if (updateVertices == rows) return true;
        for (Vertex v : updateVertices) rowByVertex.at(v) = -1;
    }
    for (std::size_t r = 0; r < rows.size(); ++r) rowByVertex.at(rows[r]) = static_cast<int>(r);
    return false;
}

// A zero forcing column has zero response in the factored water system.
// Restore the original P/T/X order before checking the full residual and
// adding coil derivatives, which can populate otherwise empty columns.
bool HumiditySolverContext::solveSensitivity(const Eigen::MatrixXd& forcing, Eigen::MatrixXd& response,
                                             double tol) const {
    if (!factorized || !solver || forcing.rows()!=matrix.rows()) return false;
    std::vector<int> active;
    active.reserve(forcing.cols());
    for (int j=0;j<forcing.cols();++j)
        if ((forcing.col(j).array()!=0.).any()) active.push_back(j);

    response.setZero(forcing.rows(),forcing.cols());
    if (active.empty()) return true;
    Eigen::MatrixXd packed(forcing.rows(),active.size());
    for (int j=0;j<packed.cols();++j) packed.col(j)=forcing.col(active[j]);
    // Apply the SparseLU permutations to the entire RHS block. The
    // triangular solves and their order are the same as for a single RHS.
    packed.applyOnTheLeft(solver->rowsPermutation());
    solver->matrixL().solveInPlace(packed);
    solver->matrixU().solveInPlace(packed);
    packed.applyOnTheLeft(solver->colsPermutation().inverse());
    if (solver->info()!=Eigen::Success || !packed.allFinite()) return false;
    for (int j=0;j<packed.cols();++j) response.col(active[j])=packed.col(j);
    const double norm=forcing.norm(), err=(matrix*response-forcing).norm();
    return std::isfinite(err) && err<=(norm>0. ? tol*norm : tol);
}

void HumiditySolverContext::invalidate() {
    updateVertices.clear();
    rowByVertex.clear();
    fixedHumidityVertices.clear();
    matrix.resize(0, 0);
    solver.reset();
    rhs.resize(0);
    solution.resize(0);
    entries.clear();
    analyzed = false;
    factorized = false;
    lastRelativeResidual = 0.0;
    // 累積メトリクスは診断用に保持する
}

SolveStats solveHumidityImplicitStep(const Graph& tGraph,
                                     const HumidityNetworkTerms& terms,
                                     double dt,
                                     double tolerance,
                                     HumiditySolverContext& ctx,
                                     const std::unordered_map<Vertex, double>* fixedHumidity,
                                     const std::vector<Vertex>* updateVerticesOverride) {
    // 応答計算（updateHumidistatRequests）は空調ノードを未知数から外して解く。
    // 項全体を複製せず、未知数の並びだけ差し替える（#233）。
    const std::vector<Vertex>& updateVertices =
        updateVerticesOverride ? *updateVerticesOverride : terms.updateVertices;
    const double tol = (tolerance > 0.0) ? tolerance : 1e-9;
    SolveStats stats{};
    const int n = static_cast<int>(updateVertices.size());
    ctx.fixedHumidityVertices.clear();
    if (fixedHumidity)
        for (const auto& kv : *fixedHumidity) ctx.fixedHumidityVertices.insert(kv.first);
    if (n <= 0) return stats;

    if (ctx.xN.size() < static_cast<size_t>(tGraph.vertexCount()) ||
        ctx.xIterate.size() < static_cast<size_t>(tGraph.vertexCount())) {
        failSolve(stats);
        return stats;
    }

    const bool sameRows = ctx.prepareRowIndex(updateVertices, tGraph.vertexCount());
    using Triplet = Eigen::Triplet<double>;
    // 同一 source への複数換気枝（連鎖展開の重複キー等）は合算する。
    // 先頭だけ返すと outSum 側の大流量だけが残り、室内が過乾燥する。
    auto inflowFrom = [&](size_t i, Vertex sv) -> double {
        double sum = 0.0;
        for (const auto& in : terms.inflow[i]) {
            if (in.first == sv) sum += in.second;
        }
        return sum;
    };

    std::vector<Triplet> trips;
    trips.reserve(static_cast<size_t>(n) * 8);
    Eigen::VectorXd bOut(n);
    // 構造スロットは係数0でも残す（SparseLU の pattern 固定用）
    auto addStructural = [&](int row, Vertex colV, double coeff, double& rhsKnown) {
        const int col = ctx.rowIndex(colV);
        if (col >= 0) {
            trips.emplace_back(row, col, coeff);
        } else if (std::abs(coeff) > 0.0) {
            rhsKnown -= coeff * ctx.xIterate[idxOf(colV)];
        }
    };

    for (int r = 0; r < n; ++r) {
        const Vertex v = updateVertices[static_cast<size_t>(r)];
        const size_t i = idxOf(v);
        if (assembleAlgebraicRow(terms, fixedHumidity, v, r, trips, bOut, addStructural)) continue;
        const auto [cap, g] = moistureRow(tGraph, terms, v);

        const bool transient = cap > 0.0;
        if (!transient && holdInitialHumidity(terms, i, g)) {
            // Keep zero-valued ventilation slots for the fixed sparse pattern.
            double rhs = 0.0;
            trips.emplace_back(r, r, 1.0);
            if (i < terms.ventNeighbors.size()) {
                for (const Vertex nv : terms.ventNeighbors[i]) {
                    addStructural(r, nv, 0.0, rhs);
                }
            }
            // No inventory or transport: retain the accepted start state.
            bOut[r] = ctx.xN[i];
            continue;
        }

        // One water balance for both storage and massless mixing nodes.
        // Retain the existing row scaling and arithmetic order.
        double diag = transient ? 1.0 + dt * terms.outSum[i] / cap : terms.outSum[i];
        double rhs = transient ? ctx.xN[i] + dt * (g / cap) : g;
        if (i < terms.ventNeighbors.size()) {
            for (const Vertex nv : terms.ventNeighbors[i]) {
                const double md = inflowFrom(i, nv);
                addStructural(r, nv, transient ? -dt * md / cap : -md, rhs);
            }
        }
        for (const auto& lk : terms.moistureLinks[i]) {
            const double k = transient ? dt * (lk.second / cap) : lk.second;
            diag += k;
            addStructural(r, lk.first, -k, rhs);
        }
        trips.emplace_back(r, r, diag);
        bOut[r] = rhs;
    }

    const bool patternSame = sameRows && ctx.analyzed && ctx.solver && sameStructure(ctx.entries, trips);
    const bool coeffsSame = patternSame && ctx.factorized &&
        std::equal(trips.begin(), trips.end(), ctx.entries.begin(),
                   [](const auto& a, const auto& b) { return a.value()==b.value(); });
    if (!coeffsSame) {
        ctx.matrix.resize(n, n);
        ctx.matrix.setFromTriplets(trips.begin(), trips.end());
        ctx.entries.swap(trips);
        ctx.updateVertices = updateVertices;
        if (!factorizeHumidityMatrix(ctx, stats, patternSame)) return stats;
    } else if (ctx.solution.size()==n && ctx.rhs.size()==n &&
               ctx.lastRelativeResidual<=tol && ctx.rhs==bOut) {
        ++ctx.solutionReuse;
        stats.solutionReuse = 1;
        stats.iterations = 1;
        stats.finalRelativeResidual = ctx.lastRelativeResidual;
        if (!applyHumiditySolution(ctx, tGraph, updateVertices)) {
            failSolve(stats);
            ctx.factorized = false;
        }
        return stats;
    } else {
        ++ctx.rhsOnlySolves;
        stats.rhsOnlySolves = 1;
    }

    ctx.rhs.swap(bOut);
    ctx.solution = ctx.solver->solve(ctx.rhs);
    stats.iterations = 1;
    stats.converged = (ctx.solver->info() == Eigen::Success);
    if (!stats.converged || ctx.solution.size() != n) {
        failSolve(stats);
    } else if (checkHumidityResidual(ctx, stats, tol) &&
               !applyHumiditySolution(ctx, tGraph, updateVertices)) {
        failSolve(stats);
    }
    if (!stats.converged) ctx.solution.resize(0);
    return stats;
}

void applyHumidityStateToGraphs(Graph& tGraph,
                                Graph& vGraph,
                                const std::unordered_map<std::string, Vertex>& vKeyToV,
                                const std::vector<Vertex>& updateVertices,
                                const std::vector<double>& xNew) {
    for (Vertex v : updateVertices) {
        const size_t i = idxOf(v);
        tGraph[v].current_x = xNew[i];
        tGraph[v].current_w = xNew[i];
        auto itV = vKeyToV.find(tGraph[v].key);
        if (itV != vKeyToV.end()) {
            vGraph[itV->second].current_x = xNew[i];
        }
    }
}

void evaluateMoistureBalanceTerms(const Graph& tGraph,
                                  const HumidityNetworkTerms& terms,
                                  const std::vector<double>& xN,
                                  double dt,
                                  MoistureBalanceTerms& out) {
    const size_t nV = static_cast<size_t>(tGraph.vertexCount());
    // 前回と同じ節点集合なら、対象の節点だけを上書きする（ほかは0のまま）。
    if (!(dt > 0.0) || terms.nodes.empty() || out.nodes != terms.nodes || out.residual.size() != nV) {
        for (auto* values : {&out.ventilationTransport, &out.vaporGeneration, &out.materialTransport,
                             &out.materialPhaseChange, &out.airconCondensation, &out.storage, &out.residual})
            values->assign(nV, 0.0);
        out.nodes = terms.nodes;
    }
    out.maxAbsResidual = 0.0;
    if (!(dt > 0.0) || nV == 0) {
        return;
    }

    std::vector<Vertex> allNodes;
    if (terms.nodes.empty()) {
        const auto& range = tGraph.vertices();
        allNodes.assign(range.begin(), range.end());
    }
    const std::vector<Vertex>& nodes = terms.nodes.empty() ? allNodes : terms.nodes;

    auto xOf = [&](Vertex v) -> double {
        return tGraph[v].current_x;
    };

    std::unordered_set<Vertex> active;
    active.reserve(terms.updateVertices.size() * 2 + 1);
    for (Vertex v : terms.updateVertices) {
        if (!terms.boundaryMix.count(v)) active.insert(v);
    }

    // 理想空調の除湿対象は節点ごとではなく、先に一度だけ集める。
    // 内側で全節点を探すと N² になり、等級6（約3000節点）では湿度更新の大半を占めた。
    std::unordered_set<std::string> idealSetKeys;
    for (Vertex ac : nodes) {
        const auto& n = tGraph[ac];
        if (!aircon::humidity_control::idealRoomLoadHumidityActive(n)) continue;
        if (!n.set_node.empty()) {
            idealSetKeys.insert(n.set_node);
        }
    }

    for (Vertex v : nodes) {
        const size_t i = idxOf(v);
        const double xi = xOf(v);

        double vent = 0.0;
        if (i < terms.outSum.size()) {
            vent -= terms.outSum[i] * xi;
        }
        if (i < terms.inflow.size()) {
            for (const auto& in : terms.inflow[i]) {
                vent += in.second * xOf(in.first);
            }
        }
        out.ventilationTransport[i] = vent;

        const auto [cap, generation] = moistureRow(tGraph, terms, v);
        out.vaporGeneration[i] = generation;

        double matAll = 0.0;
        if (i < terms.moistureLinks.size()) {
            for (const auto& lk : terms.moistureLinks[i]) {
                matAll += lk.second * (xOf(lk.first) - xi);
            }
        }
        out.materialTransport[i] = matAll;

        double matPhase = 0.0;
        if (i < terms.phaseChangeLinks.size()) {
            for (const auto& lk : terms.phaseChangeLinks[i]) {
                matPhase += lk.second * (xOf(lk.first) - xi);
            }
        }
        out.materialPhaseChange[i] = matPhase;

        // 診断専用: 吹出境界に織込み済みのため残差には入れない
        out.airconCondensation[i] = tGraph[v].getTypeCode() == VertexProperties::TypeCode::Aircon
            ? -std::max(0.0, tGraph[v].aircon_moisture_removal_kg_s) : 0.0;

        if (cap > 0.0 && i < xN.size()) {
            out.storage[i] = cap * (xi - xN[i]) / dt;
        } else {
            out.storage[i] = 0.0;
        }

        out.residual[i] = out.storage[i]
                          - (out.ventilationTransport[i] + out.vaporGeneration[i]
                             + out.materialTransport[i]);
        // Ideal-room-load set nodes keep a nonzero residual that is the AC sink;
        // do not treat it as an unsolved moisture defect.
        const bool idealSetNode = idealSetKeys.count(tGraph[v].key) != 0;
        // 方程式を解いた calc_x ノードのみ residual を検算する
        if (active.count(v) != 0 && !idealSetNode) {
            out.maxAbsResidual = std::max(out.maxAbsResidual, std::abs(out.residual[i]));
        }
    }
}

} // namespace core::humidity
