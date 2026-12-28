#include "simulation_data_profile.h"
#include "transport/concentration_solver.h"

#include "network/contaminant_network.h"
#include "network/ventilation_network.h"
#include "transport/concentration_exponential.h"
#include "utils/utils.h"

#include <algorithm>
#include <cmath>
#include <Eigen/SparseLU>
#include <vector>

namespace transport {
namespace {
constexpr double kConcentrationNegEpsilon = 1e-12;

// 各節点を直接、微分系または代数系の行に対応させる。境界は -1。
struct ConcentrationSystem {
    const Graph& graph;
    const ContaminantNetworkTerms& terms;
    std::vector<int> local;
    std::vector<Vertex> diff, alg;
    Eigen::MatrixXd X;
    Eigen::VectorXd y;

    bool dynamic(Vertex v) const { return graph[v].v > 0.0; }

    ConcentrationSystem(const Graph& nodes, const ContaminantNetworkTerms& flows)
        : graph(nodes), terms(flows), local(nodes.vertexCount(), -1) {
        for (Vertex v : terms.updateVertices) {
            auto& rows = dynamic(v) ? diff : alg;
            local[v] = static_cast<int>(rows.size());
            rows.push_back(v);
        }
    }

    double loss(Vertex v) const {
        return terms.outSum[v] + std::max(0.0, graph[v].v) * graph[v].current_beta;
    }

    // 発生と固定境界からの流入。全節点の検証が済むまで graph は前時刻の値を保持する。
    double source(Vertex v) const {
        const auto gen = terms.genByVertex.find(v);
        double value = gen == terms.genByVertex.end() ? 0.0 : gen->second;
        for (const auto& [u, q] : terms.inflow[v])
            if (local[u] < 0) value += q * graph[u].current_c;
        return value;
    }

    // ゼロ容量節点の定常混合式を複数右辺で解き、c_a = X c_d + y とする。
    bool eliminate() {
        const int na = static_cast<int>(alg.size()), nd = static_cast<int>(diff.size());
        using SparseMatrix = Eigen::SparseMatrix<double>;
        std::vector<Eigen::Triplet<double>> entries;
        Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(na, nd + 1);
        for (int a = 0; a < na; ++a) {
            const Vertex v = alg[a];
            // 出口がない場合は除去前流入量で混合。孤立して発生もなければ旧値を保持。
            double diagonal = loss(v);
            if (diagonal == 0.0) diagonal = terms.inSum[v];
            rhs(a, nd) = source(v);
            if (diagonal == 0.0 && terms.inflow[v].empty() && rhs(a, nd) == 0.0) {
                diagonal = 1.0;
                rhs(a, nd) = graph[v].current_c;
            }
            entries.emplace_back(a, a, diagonal);
            for (const auto& [u, q] : terms.inflow[v]) {
                if (local[u] < 0 || q == 0.0) continue;
                if (dynamic(u)) rhs(a, local[u]) += q;
                else entries.emplace_back(a, local[u], -q);
            }
        }
        SparseMatrix matrix(na, na);
        matrix.setFromTriplets(entries.begin(), entries.end());
        Eigen::SparseLU<SparseMatrix> solver;
        solver.compute(matrix);
        if (solver.info() != Eigen::Success) return false;
        const Eigen::MatrixXd solved = solver.solve(rhs);
        if (solver.info() != Eigen::Success || !solved.allFinite() ||
            (matrix * solved - rhs).lpNorm<Eigen::Infinity>() >
                1e-10 * std::max(1e-30, rhs.lpNorm<Eigen::Infinity>())) return false;
        X = solved.leftCols(nd);
        y = solved.col(nd);
        return true;
    }

    // 微分節点の容量は基準乾き空気質量 ρ0 V を ρ0 で割った V。
    bool advance(double dt, ConcentrationExpCache& cache, Eigen::VectorXd& next) const {
        namespace cexp = concentration_exp;
        const int nd = static_cast<int>(diff.size());
        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(nd, nd);
        Eigen::VectorXd b(nd), cd(nd);
        Eigen::MatrixXd fromAlg = Eigen::MatrixXd::Zero(nd, alg.size());
        for (int d = 0; d < nd; ++d) {
            const Vertex v = diff[d];
            const double invV = 1.0 / graph[v].v;
            A(d, d) -= loss(v) * invV;
            b[d] = source(v) * invV;
            cd[d] = graph[v].current_c;
            for (const auto& [u, q] : terms.inflow[v]) {
                if (local[u] < 0 || q == 0.0) continue;
                auto& block = dynamic(u) ? A : fromAlg;
                block(d, local[u]) += q * invV;
            }
        }
        if (!alg.empty()) {
            A += fromAlg * X;
            b += fromAlg * y;
        }
        if (nd > cexp::kDenseLimit) return cexp::advanceKrylov(A, b, cd, dt, next);
        if (!(cache.valid && cache.dt == dt && cache.A.rows() == nd && cache.A == A && cache.b == b)) {
            cache.E = cexp::augmentedExponential(A, b, dt);
            cache.A = A;
            cache.b = b;
            cache.dt = dt;
            cache.valid = cache.E.allFinite();
        }
        if (!cache.valid) return false;
        next = cexp::applyAugmented(cache.E, cd);
        return true;
    }
};
} // namespace

ConcentrationSolveStats updateConcentrationIfEnabled(const SimulationConstants& constants,
                                                     VentilationNetwork& ventNetwork,
                                                     Graph& nodeGraph,
                                                     ConstNodeStateView nodeState,
                                                     ContaminantNetwork& contaminantNetwork,
                                                     std::ostream& logs,
                                                     TimingList& timings,
                                                     const std::string& meta) {
    ConcentrationSolveStats stats{};
    if (!constants.concentrationCalc) return stats;
    const bool logEnabled = constants.logVerbosity >= 1;

    simulation::data_profile::Timer dataTimer(simulation::data_profile::Phase::Concentration);
    ScopedTimer timer(timings, "concentration_update", meta);

    const double dt = static_cast<double>(constants.timestep);
    if (!(dt > 0.0)) return stats;

    ContaminantNetworkTerms terms;
    contaminantNetwork.buildTerms(nodeState, ventNetwork, terms, constants);
    stats.activeVertices = static_cast<int>(terms.updateVertices.size());
    if (terms.updateVertices.empty()) return stats;

    // 有限体積の同時輸送: V dc/dt = g + Σ(q_eff c_src) − (Σq_out + Vβ) c。
    // 区間内で流量・発生量・境界濃度を一定とし、連立系を指数で厳密に進める
    // （c(Δt) = e^{AΔt} c0 + Δt φ1(AΔt) b）。刻み幅による誤差はなく、
    // つながり方で方式を変えない。ゼロ容量節点は代数式として消去し、
    // 時刻の終わりの値を求める。閉鎖系の ΣV c を保存する。
    ConcentrationSystem system(nodeGraph, terms);
    Eigen::VectorXd cd, ca;
    if ((!system.alg.empty() && !system.eliminate()) ||
        (!system.diff.empty() && !system.advance(dt, contaminantNetwork.expCache(), cd))) {
        stats.converged = false;
        return stats;
    }
    if (!system.alg.empty()) ca = system.X * cd + system.y;
    const auto concentration = [&](Vertex v) {
        return (system.dynamic(v) ? cd : ca)[system.local[v]];
    };

    // 指数・消去の丸め誤差で生じるごく小さな負値は許し、0 に丸める。
    double scale = 1.0;
    for (Vertex v : terms.updateVertices)
        scale = std::max({scale, std::abs(nodeGraph[v].current_c), std::abs(concentration(v))});
    const double negTol = std::max(kConcentrationNegEpsilon, 1e-10 * scale);

    // 検証してから一括反映（失敗時は旧状態を維持）
    for (Vertex v : terms.updateVertices) {
        const double ci = concentration(v);
        if (!std::isfinite(ci) || ci < -negTol) {
            stats.converged = false;
            stats.updated = false;
            if (logEnabled) {
                writeDomainLog(logs, "濃度",
                    "[ERROR] 更新失敗: 非有限または負の濃度 node=" + nodeGraph[v].key);
            }
            return stats;
        }
    }

    auto& vGraph = ventNetwork.getGraph();
    const auto& vKeyToV = ventNetwork.getKeyToVertex();
    for (Vertex v : terms.updateVertices) {
        const double ci = std::max(concentration(v), 0.0);
        nodeGraph[v].current_c = ci;
        auto itV = vKeyToV.find(nodeGraph[v].key);
        if (itV != vKeyToV.end()) {
            vGraph[itV->second].current_c = ci;
        }
    }
    stats.converged = true;
    stats.updated = true;
    if (logEnabled) {
        writeDomainLog(logs, "濃度",
            "更新完了: nodes=" + std::to_string(terms.updateVertices.size()));
    }
    return stats;
}

} // namespace transport
