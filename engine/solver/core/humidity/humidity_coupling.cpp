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
    const double relResidual = relativeResidual(residual.norm(), ctx.rhs.norm());
    stats.finalRelativeResidual = relResidual;
    ctx.lastRelativeResidual = relResidual;
    if (!(relResidual <= tol) || !std::isfinite(relResidual)) {
        stats.converged = false;
        return false;
    }
    return true;
}

using FixedHumidity = std::unordered_map<Vertex, double>;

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

using Entries = std::vector<Eigen::Triplet<double>>;

// Unknowns retain even a zero coefficient for the symbolic factorization.
// Known boundary values move to the RHS in the original branch order.
struct HumidityAssembly {
    HumiditySolverContext& ctx;
    const HumidityNetworkTerms& terms;
    Entries entries;
    Eigen::VectorXd rhs;

    HumidityAssembly(HumiditySolverContext& context, const HumidityNetworkTerms& network, int n)
        : ctx(context), terms(network), rhs(n) {
        entries.reserve(static_cast<size_t>(n) * 8);
    }

    void addColumn(int r, Vertex from, double coeff) {
        const int col = ctx.rowIndex(from);
        if (col >= 0) entries.emplace_back(r, col, coeff);
        else if (std::abs(coeff) > 0.) rhs[r] -= coeff * ctx.xIterate[idxOf(from)];
    }

    // A prescribed humidistat response overrides any mixing equation.
    bool boundaryRow(int r, Vertex v, const FixedHumidity* prescribed) {
        if (prescribed) {
            const auto it = prescribed->find(v);
            if (it != prescribed->end()) {
                entries.emplace_back(r, r, 1.);
                rhs[r] = it->second;
                return true;
            }
        }
        const auto mix = terms.boundaryMix.find(v);
        if (mix == terms.boundaryMix.end()) return false;
        rhs[r] = 0.;
        for (const auto& [from, weight] : mix->second) addColumn(r, from, -weight);
        entries.emplace_back(r, r, 1.);
        return true;
    }

    double inflowFrom(size_t i, Vertex from) const {
        // Parallel branches share a single structural column.
        double md = 0.;
        for (const auto& in : terms.inflow[i])
            if (in.first == from) md += in.second;
        return md;
    }

    void balanceRow(int r, Vertex v, MoistureRow row, double dt) {
        const auto i = idxOf(v);
        const auto [cap, g] = row;
        const bool transient = cap > 0.;
        const bool isolated = !transient && holdInitialHumidity(terms, i, g);
        // Isolated rows keep the start value and contribute no drain response.
        // The identity entry precedes their zero ventilation slots.
        if (isolated) {
            ctx.fixedHumidityVertices.emplace(v, HumiditySolverContext::FixedRow::Isolated);
            entries.emplace_back(r, r, 1.);
            rhs[r] = ctx.xN[i];
        } else {
            rhs[r] = transient ? ctx.xN[i] + dt * (g / cap) : g;
        }
        if (i < terms.ventNeighbors.size()) {
            for (Vertex from : terms.ventNeighbors[i]) {
                double coefficient = 0.;
                if (!isolated) {
                    const double md = inflowFrom(i, from);
                    coefficient = transient ? -dt * md / cap : -md;
                }
                addColumn(r, from, coefficient);
            }
        }
        if (isolated) return;
        double diag = transient ? 1. + dt * terms.outSum[i] / cap : terms.outSum[i];
        for (const auto& [from, link] : terms.moistureLinks[i]) {
            const double k = transient ? dt * (link / cap) : link;
            diag += k;
            addColumn(r, from, -k);
        }
        entries.emplace_back(r, r, diag);
    }
};

// Reuse symbolic analysis only for the same ordered rows and structural
// entries, including explicit zeros. Compare the assembled coefficients
// themselves so boundary values that affect only b can reuse the factors.
bool sameStructure(const Entries& a, const Entries& b) {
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
    const auto backsolve=[&](Eigen::MatrixXd& block) {
        block.applyOnTheLeft(solver->rowsPermutation());
        solver->matrixL().solveInPlace(block);
        solver->matrixU().solveInPlace(block);
        block.applyOnTheLeft(solver->colsPermutation().inverse());
        return solver->info()==Eigen::Success && block.allFinite();
    };
    if (!backsolve(packed)) return false;
    for (int j=0;j<packed.cols();++j) response.col(active[j])=packed.col(j);
    // A closed recirculation can subtract large opposing transport terms.
    // Improve the same linear solution rather than weakening its residual
    // test. Use the existing factors; ordinary accurate solves cost nothing.
    const double scale=forcing.norm();
    Eigen::MatrixXd defect=forcing-matrix*response;
    for (int i=0;i<2 && !residualWithin(defect.norm(),scale,tol);++i) {
        Eigen::MatrixXd correction=defect;
        if (!backsolve(correction)) return false;
        response+=correction;
        defect=forcing-matrix*response;
    }
    return response.allFinite() && residualWithin(defect.norm(),scale,tol);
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
    const double tol = linearTolerance(tolerance);
    SolveStats stats{};
    const int n = static_cast<int>(updateVertices.size());
    ctx.fixedHumidityVertices.clear();
    if (fixedHumidity)
        for (const auto& kv : *fixedHumidity) ctx.fixedHumidityVertices.emplace(kv.first,HumiditySolverContext::FixedRow::Prescribed);
    if (n <= 0) return stats;

    if (ctx.xN.size() < static_cast<size_t>(tGraph.vertexCount()) ||
        ctx.xIterate.size() < static_cast<size_t>(tGraph.vertexCount())) {
        failSolve(stats);
        return stats;
    }

    const bool sameRows = ctx.prepareRowIndex(updateVertices, tGraph.vertexCount());
    HumidityAssembly system(ctx, terms, n);
    for (int r = 0; r < n; ++r) {
        const Vertex v = updateVertices[static_cast<size_t>(r)];
        if (!system.boundaryRow(r, v, fixedHumidity))
            system.balanceRow(r, v, moistureRow(tGraph, terms, v), dt);
    }

    auto& trips = system.entries;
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
               ctx.lastRelativeResidual<=tol && ctx.rhs==system.rhs) {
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

    ctx.rhs.swap(system.rhs);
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

    std::unordered_set<std::string> idealSetKeys;
    for (Vertex v : nodes) {
        const size_t i = idxOf(v);
        const double xi = xOf(v);
        const auto& node = tGraph[v];
        if (aircon::humidity_control::idealRoomLoadHumidityActive(node) && !node.set_node.empty())
            idealSetKeys.insert(node.set_node);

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

        const auto netTransfer = [&](const WeightedVertexLinks& links) {
            double sum = 0.0;
            if (i < links.size())
                for (const auto& [from, k] : links[i]) sum += k * (xOf(from) - xi);
            return sum;
        };
        out.materialTransport[i] = netTransfer(terms.moistureLinks);
        out.materialPhaseChange[i] = netTransfer(terms.phaseChangeLinks);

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
    }

    // Only the solved inventory rows contribute. An ideal room's residual
    // is the requested sink, and an HRV mixing row has units of kg/kg.
    for (Vertex v : terms.updateVertices) {
        if (terms.boundaryMix.count(v) || idealSetKeys.count(tGraph[v].key)) continue;
        out.maxAbsResidual = std::max(out.maxAbsResidual, std::abs(out.residual[v]));
    }
}

} // namespace core::humidity
