#include "simulation_data_profile.h"
#include "transport/concentration_solver.h"

#include "network/contaminant_network.h"
#include "network/ventilation_network.h"
#include "transport/concentration_exponential.h"
#include "utils/utils.h"

#include <algorithm>
#include <cmath>
#include <Eigen/SparseLU>
#include <limits>
#include <vector>

#include <boost/range/iterator_range.hpp>

namespace transport {
namespace {
constexpr double kConcentrationNegEpsilon = 1e-12;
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

    auto& tGraph = nodeGraph;
    auto& vGraph = ventNetwork.getGraph();
    const auto& vKeyToV = ventNetwork.getKeyToVertex();

    const double dt = static_cast<double>(constants.timestep);
    if (!(dt > 0.0)) return stats;

    auto idxOf = [](Vertex v) -> size_t { return static_cast<size_t>(v); };
    const size_t nV = static_cast<size_t>(boost::num_vertices(tGraph));

    // c(t) の前値（全ノード）
    std::vector<double> cOld(nV, 0.0);
    for (auto v : boost::make_iterator_range(boost::vertices(tGraph))) {
        cOld[idxOf(v)] = tGraph[v].current_c;
    }

    ContaminantNetworkTerms terms;
    contaminantNetwork.buildTerms(nodeState, ventNetwork, terms, constants);
    stats.activeVertices = static_cast<int>(terms.updateVertices.size());
    if (terms.updateVertices.empty()) {
        stats.converged = true;
        return stats;
    }

    // 有限体積の同時輸送: V dc/dt = g + Σ(q_eff c_src) − (Σq_out + Vβ) c。
    // 区間内で流量・発生量・境界濃度を一定とし、連立系を指数で厳密に進める
    // （c(Δt) = e^{AΔt} c0 + Δt φ1(AΔt) b）。刻み幅による誤差はなく、
    // つながり方で方式を変えない。ゼロ容量節点は代数式として消去し、
    // 時刻の終わりの値を求める。閉鎖系の ΣV c を保存する。
    const int n = static_cast<int>(terms.updateVertices.size());
    std::vector<int> rowByVertex(nV, -1);
    for (int r = 0; r < n; ++r) rowByVertex[idxOf(terms.updateVertices[r])] = r;

    // 行ごとの容量・除去量・既知の流入（発生と境界）。混合比の容量は
    // 湿気と同じ基準乾き空気質量 ρ0 V を ρ0 で割った V とする。
    std::vector<double> volume(n), loss(n), known(n);
    for (int r = 0; r < n; ++r) {
        const Vertex v = terms.updateVertices[r];
        const size_t i = idxOf(v);
        volume[r] = std::max(0.0, tGraph[v].v);
        loss[r] = terms.outSum[i] + volume[r] * tGraph[v].current_beta;
        const auto gen = terms.genByVertex.find(v);
        known[r] = gen == terms.genByVertex.end() ? 0.0 : gen->second;
        for (const auto& in : terms.inflow[i]) {
            if (rowByVertex[idxOf(in.first)] < 0) known[r] += in.second * cOld[idxOf(in.first)];
        }
    }

    // 微分節点（V>0）と代数節点（V=0）に分ける。
    std::vector<int> local(n, -1);
    std::vector<int> diffRows, algRows;
    for (int r = 0; r < n; ++r) {
        if (volume[r] > 0.0) {
            local[r] = static_cast<int>(diffRows.size());
            diffRows.push_back(r);
        } else {
            local[r] = static_cast<int>(algRows.size());
            algRows.push_back(r);
        }
    }
    const int nd = static_cast<int>(diffRows.size());
    const int na = static_cast<int>(algRows.size());

    // 代数節点: diag c_a − Σ_a q c_a' = Σ_d q c_d + known。c_a = X c_d + y として消去する。
    Eigen::MatrixXd X = Eigen::MatrixXd::Zero(na, nd);
    Eigen::VectorXd y = Eigen::VectorXd::Zero(na);
    if (na > 0) {
        using SparseMatrix = Eigen::SparseMatrix<double>;
        std::vector<Eigen::Triplet<double>> entries;
        Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(na, nd + 1);
        for (int a = 0; a < na; ++a) {
            const int r = algRows[a];
            const size_t i = idxOf(terms.updateVertices[r]);
            double diagonal = loss[r];
            double source = known[r];
            // 出口のないゼロ容量混合節点は、除去前流入量で混合する。
            if (diagonal == 0.0) diagonal = terms.inSum[i];
            bool hold = false;
            if (diagonal == 0.0 && terms.inflow[i].empty() && source == 0.0) {
                // 流れも発生もない孤立節点は旧値を保持する。
                diagonal = 1.0;
                source = cOld[i];
                hold = true;
            }
            entries.emplace_back(a, a, diagonal);
            rhs(a, nd) = source;
            if (hold) continue;
            for (const auto& in : terms.inflow[i]) {
                const int col = rowByVertex[idxOf(in.first)];
                if (col < 0 || in.second == 0.0) continue;
                if (volume[col] > 0.0) rhs(a, local[col]) += in.second;
                else entries.emplace_back(a, local[col], -in.second);
            }
        }
        SparseMatrix matrix(na, na);
        matrix.setFromTriplets(entries.begin(), entries.end());
        Eigen::SparseLU<SparseMatrix> solver;
        solver.compute(matrix);
        if (solver.info() != Eigen::Success) {
            stats.converged = false;
            return stats;
        }
        const Eigen::MatrixXd solved = solver.solve(rhs);
        if (solver.info() != Eigen::Success || !solved.allFinite() ||
            (matrix * solved - rhs).lpNorm<Eigen::Infinity>() >
                1e-10 * std::max(1e-30, rhs.lpNorm<Eigen::Infinity>())) {
            stats.converged = false;
            return stats;
        }
        X = solved.leftCols(nd);
        y = solved.col(nd);
    }

    // 微分節点: dc_d/dt = A c_d + b（代数節点を消去した後の係数）
    Eigen::VectorXd cd(nd);
    if (nd > 0) {
        Eigen::MatrixXd A = Eigen::MatrixXd::Zero(nd, nd);
        Eigen::VectorXd b = Eigen::VectorXd::Zero(nd);
        Eigen::MatrixXd fromAlg = Eigen::MatrixXd::Zero(nd, na); // 代数節点からの流入 q
        for (int d = 0; d < nd; ++d) {
            const int r = diffRows[d];
            const size_t i = idxOf(terms.updateVertices[r]);
            const double invV = 1.0 / volume[r];
            A(d, d) -= loss[r] * invV;
            b[d] = known[r] * invV;
            cd[d] = cOld[i];
            for (const auto& in : terms.inflow[i]) {
                const int col = rowByVertex[idxOf(in.first)];
                if (col < 0 || in.second == 0.0) continue;
                if (volume[col] > 0.0) A(d, local[col]) += in.second * invV;
                else fromAlg(d, local[col]) += in.second * invV;
            }
        }
        if (na > 0) {
            A += fromAlg * X;
            b += fromAlg * y;
        }

        namespace cexp = concentration_exp;
        Eigen::VectorXd next;
        if (nd <= cexp::kDenseLimit) {
            auto& cache = contaminantNetwork.expCache();
            if (!(cache.valid && cache.dt == dt && cache.A.rows() == nd && cache.A == A && cache.b == b)) {
                cache.E = cexp::augmentedExponential(A, b, dt);
                cache.A = A;
                cache.b = b;
                cache.dt = dt;
                cache.valid = cache.E.allFinite();
            }
            if (!cache.valid) {
                stats.converged = false;
                return stats;
            }
            next = cexp::applyAugmented(cache.E, cd);
        } else if (!cexp::advanceKrylov(A, b, cd, dt, next)) {
            stats.converged = false;
            return stats;
        }
        cd = next;
    }

    std::vector<double> cNew = cOld;
    for (int d = 0; d < nd; ++d) cNew[idxOf(terms.updateVertices[diffRows[d]])] = cd[d];
    if (na > 0) {
        const Eigen::VectorXd ca = X * cd + y;
        for (int a = 0; a < na; ++a) cNew[idxOf(terms.updateVertices[algRows[a]])] = ca[a];
    }

    // 指数・消去の丸め誤差で生じるごく小さな負値は許し、0 に丸める。
    double scale = 1.0;
    for (int r = 0; r < n; ++r) {
        const size_t i = idxOf(terms.updateVertices[r]);
        scale = std::max({scale, std::abs(cOld[i]), std::abs(cNew[i])});
    }
    const double negTol = std::max(kConcentrationNegEpsilon, 1e-10 * scale);

    // 検証してから一括反映（失敗時は旧状態を維持）
    for (Vertex v : terms.updateVertices) {
        const double ci = cNew[idxOf(v)];
        if (!std::isfinite(ci) || ci < -negTol) {
            stats.converged = false;
            stats.updated = false;
            if (logEnabled) {
                writeDomainLog(logs, "濃度",
                    "[ERROR] 更新失敗: 非有限または負の濃度 node=" + tGraph[v].key);
            }
            return stats;
        }
    }

    for (Vertex v : terms.updateVertices) {
        const size_t i = idxOf(v);
        const double ci = (cNew[i] < 0.0) ? 0.0 : cNew[i];
        tGraph[v].current_c = ci;
        auto itV = vKeyToV.find(tGraph[v].key);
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
