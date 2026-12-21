#include "core/ventilation/pressure_newton.h"
#include "core/ventilation/newton_branches.h"

#include <Eigen/OrderingMethods>
#include <Eigen/SparseCore>
#include <Eigen/SparseQR>

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <unordered_map>
#include <vector>

namespace ventilation {
namespace {

struct BlockInfo {
    int size = 0;
    std::function<bool(double const* const*, double*, double**)> evaluate;
    std::vector<double*> parameters;
    std::vector<int> columns;  // -1: 定数ブロック
    int residualOffset = 0;
    const NewtonBalance* balance = nullptr;
    std::vector<int> slots;
    // One scalar per pressure parameter. Only valid between a successful
    // trial and its immediate acceptance in this solve.
    std::vector<double> trialJacobian;
};

struct Layout {
    std::vector<BlockInfo> blocks;
    std::vector<BranchValue> branchValues;
    std::vector<double*> unknowns;
    int numResiduals = 0;
    bool usable = true;
    const char* reason = "";
};

Layout buildLayout(const PressureNewtonProblem& problem) {
    Layout layout;
    std::unordered_map<const double*, int> column;
    for (const auto& parameter : problem.parameters) {
        double* block = parameter.value;
        if (parameter.size != 1) {
            layout.usable = false;
            layout.reason = "multi-dimensional parameter block";
            return layout;
        }
        if (parameter.constant) continue;
        column.emplace(block, static_cast<int>(layout.unknowns.size()));
        layout.unknowns.push_back(block);
    }
    BranchRegistry registry;
    layout.blocks.reserve(problem.residuals.size());
    for (const auto& residual : problem.residuals) {
        if (residual.hasLoss) {
            layout.usable = false;
            layout.reason = "loss function";
            return layout;
        }
        BlockInfo info;
        info.size = residual.size;
        info.evaluate = residual.evaluate;
        info.parameters = residual.parameters;
        info.balance = residual.balance;
        if (info.balance) {
            info.slots = info.balance->bindBranches(registry, info.parameters);
            info.trialJacobian.resize(info.parameters.size() * info.size);
        }
        info.columns.reserve(info.parameters.size());
        for (double* p : info.parameters) {
            const auto it = column.find(p);
            info.columns.push_back(it == column.end() ? -1 : it->second);
        }
        info.residualOffset = layout.numResiduals;
        layout.numResiduals += info.size;
        layout.blocks.push_back(std::move(info));
    }
    layout.branchValues.resize(registry.size());
    if (layout.unknowns.empty() || layout.numResiduals < static_cast<int>(layout.unknowns.size())) {
        layout.usable = false;
        layout.reason = "underdetermined";
    }
    return layout;
}

enum class Pass { Initial, Trial, Accepted };
using Entries = std::vector<Eigen::Triplet<double>>;

// On Trial, only the residual decides Armijo acceptance. Defer all checks of
// the saved derivatives until a further Newton step actually needs them.
bool evaluate(Layout& layout, Eigen::VectorXd& r, Pass pass, Entries& triplets) {
    r.resize(layout.numResiduals);
    std::vector<double> local;
    std::vector<double*> jac;
    std::vector<double> scratch;
    for (auto& block : layout.blocks) {
        const int m = block.size;
        auto& jacStorage = block.balance ? block.trialJacobian : scratch;
        if (pass != Pass::Accepted || !block.balance) {
            const bool needJac = block.balance || pass != Pass::Trial;
            local.assign(static_cast<size_t>(m), 0.0);
            if (needJac) {
                jac.assign(block.parameters.size(), nullptr);
                jacStorage.assign(block.parameters.size() * static_cast<size_t>(m), 0.0);
                for (size_t j = 0; j < block.parameters.size(); ++j) {
                    if (block.columns[j] >= 0) jac[j] = jacStorage.data() + j * static_cast<size_t>(m);
                }
            }
            // A retry overwrites every balance row, including both endpoints
            // of each shared branch. Generic residuals keep the original path.
            auto** derivatives = needJac ? jac.data() : nullptr;
            const bool ok = block.balance
                ? block.balance->evaluateNewton(block.parameters.data(), local.data(), derivatives,
                                                 block.slots.data(), layout.branchValues.data())
                : block.evaluate(block.parameters.data(), local.data(), derivatives);
            if (!ok) return false;
            for (int i = 0; i < m; ++i) {
                if (!std::isfinite(local[static_cast<size_t>(i)])) return false;
                r[block.residualOffset + i] = local[static_cast<size_t>(i)];
            }
        }
        if (pass != Pass::Trial) {
            for (size_t j = 0; j < block.parameters.size(); ++j) {
                if (block.columns[j] < 0) continue;
                for (int i = 0; i < m; ++i) {
                    const double v = jacStorage[j * static_cast<size_t>(m) + static_cast<size_t>(i)];
                    if (!std::isfinite(v)) return false;
                    if (v != 0.0) triplets.emplace_back(block.residualOffset + i, block.columns[j], v);
                }
            }
        }
    }
    return true;
}

} // namespace

struct PressureNewtonCache::Impl {
    explicit Impl(const PressureNewtonProblem& problem) : layout(buildLayout(problem)) {}
    Layout layout;
    bool used = false;
    using Matrix = Eigen::SparseMatrix<double>;
    Eigen::SparseQR<Matrix, Eigen::COLAMDOrdering<int>> qr;
    std::vector<int> outer, inner;
    struct Slot { int row, col, offset; };
    Matrix matrix;
    std::vector<Slot> slots;

    // Only reuse storage when every coordinate appears in the same order.
    // Always rebuild from all entries on a miss, including after a partial fill.
    bool assemble(const Entries& entries, int rows, int cols) {
        if (!slots.empty() && entries.size() == slots.size()) {
            size_t i = 0;
            for (; i < entries.size(); ++i) {
                const auto& e = entries[i];
                const auto& slot = slots[i];
                if (e.row() != slot.row || e.col() != slot.col) break;
                matrix.valuePtr()[slot.offset] = e.value();
            }
            if (i == entries.size()) return true;
        }
        slots.clear();
        matrix.resize(rows, cols);
        matrix.setFromTriplets(entries.begin(), entries.end());
        matrix.makeCompressed();
        // Preserve Eigen's summation of duplicate entries on every evaluation.
        if (entries.size() != static_cast<size_t>(matrix.nonZeros())) return false;
        slots.reserve(entries.size());
        const auto* outerIndex = matrix.outerIndexPtr();
        const auto* innerIndex = matrix.innerIndexPtr();
        for (const auto& e : entries) {
            const auto* begin = innerIndex + outerIndex[e.col()];
            const auto* end = innerIndex + outerIndex[e.col() + 1];
            const auto* pos = std::lower_bound(begin, end, e.row());
            slots.push_back({e.row(), e.col(), static_cast<int>(pos - innerIndex)});
        }
        return false;
    }

    // Matrix dimensions are fixed by layout. Zero derivatives can change
    // the compressed column pattern even when the graph is unchanged.
    bool matches(const Matrix& j) const {
        return outer.size() == static_cast<size_t>(j.outerSize() + 1) &&
               inner.size() == static_cast<size_t>(j.nonZeros()) &&
               std::equal(outer.begin(), outer.end(), j.outerIndexPtr()) &&
               std::equal(inner.begin(), inner.end(), j.innerIndexPtr());
    }
};

PressureNewtonCache::PressureNewtonCache(const PressureNewtonProblem& problem)
    : impl_(std::make_unique<Impl>(problem)) {}
PressureNewtonCache::~PressureNewtonCache() = default;

PressureNewtonResult solvePressureNewton(const PressureNewtonProblem& problem, const PressureNewtonOptions& options) {
    return PressureNewtonCache(problem).solve(options);
}

PressureNewtonResult PressureNewtonCache::solve(const PressureNewtonOptions& options) {
    static thread_local bool probing = false;
    const bool diagnostics = std::getenv("VTSIMNX_LM_PROBE") != nullptr;
    PressureNewtonResult result;
    Layout& layout = impl_->layout;
    result.reusedLayout = impl_->used;
    impl_->used = true;
    if (!layout.usable) {
        result.reason = layout.reason;
        return result;
    }
    result.usable = true;
    const int n = static_cast<int>(layout.unknowns.size());
    std::vector<double> x0(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j) x0[static_cast<size_t>(j)] = *layout.unknowns[static_cast<size_t>(j)];
    auto restore = [&]() {
        for (int j = 0; j < n; ++j) *layout.unknowns[static_cast<size_t>(j)] = x0[static_cast<size_t>(j)];
    };

    Eigen::VectorXd r;
    std::vector<Eigen::Triplet<double>> triplets;
    if (!evaluate(layout, r, Pass::Initial, triplets)) {
        result.reason = "evaluation failed";
        restore();
        return result;
    }
    double cost = 0.5 * r.squaredNorm();
    result.initialCost = result.finalCost = cost;
    auto& J = impl_->matrix;
    auto& qr = impl_->qr;
    Eigen::VectorXd trial;
    std::vector<double> xBase(static_cast<size_t>(n));

    double lambda = 1e-4;
    bool triedPrecisionRetry = false;
    int stagnant = 0;
    for (int it = 0; it < options.maxIterations; ++it) {
        if (r.cwiseAbs().maxCoeff() <= options.residualTol) {
            result.finished = true;
            break;
        }
        if (impl_->assemble(triplets, layout.numResiduals, n)) ++result.valueUpdates;
        if (J.nonZeros() == 0) {
            result.reason = "singular jacobian";
            break;
        }
        if (options.damped) {
            // Equilibrate columns and solve the augmented least-squares system,
            // avoiding condition-number squaring of J^T J. Zero columns receive
            // a scale floor, but a stationary nonzero residual remains a failure.
            const int m = layout.numResiduals;
            // Use the last already-permitted iteration as an unregularized
            // local polish. It succeeds only through the unchanged strict
            // residual target; otherwise the whole solve still restores x0.
            const double damping = it + 1 == options.maxIterations ? 0.0 : lambda;
            Entries augmented;
            Eigen::VectorXd scales(n);
            for (int j = 0; j < n; ++j) {
                scales[j] = std::max(1e-14, J.col(j).norm());
                for (Impl::Matrix::InnerIterator entry(J, j); entry; ++entry) {
                    augmented.emplace_back(entry.row(), j, entry.value() / scales[j]);
                }
                if (damping > 0.0) augmented.emplace_back(m+j, j, std::sqrt(damping));
            }
            Impl::Matrix A(m+n, n);
            A.setFromTriplets(augmented.begin(), augmented.end());
            Eigen::VectorXd rhs = Eigen::VectorXd::Zero(m+n);
            rhs.head(m) = -r;
            Eigen::SparseQR<Impl::Matrix, Eigen::COLAMDOrdering<int>> damped;
            damped.compute(A);
            ++result.factorizations;
            if (damped.info() != Eigen::Success || damped.rank() < n) {
                result.reason = "LM factorization failed";
                break;
            }
            const Eigen::VectorXd delta = damped.solve(rhs);
            Eigen::VectorXd step = delta.cwiseQuotient(scales);
            if (damped.info() != Eigen::Success || !step.allFinite()) {
                result.reason = "LM step failed";
                break;
            }
            bool moved = false;
            for (int j = 0; j < n; ++j) {
                double& x = *layout.unknowns[j];
                xBase[j] = x;
                x += step[j];
                // Trust-region prediction must correspond to the pressure
                // actually represented in the trial, including rounding.
                step[j] = x - xBase[j];
                moved |= step[j] != 0.;
            }
            ++result.iterations;
            if (!moved) {
                // Increasing damping can round every component to zero even
                // when the undamped correction has a representable root.
                // Try the existing minimum damping once, then retain failure.
                if (!triedPrecisionRetry && lambda > 1e-16) {
                    triedPrecisionRetry = true;
                    lambda = 1e-16;
                    continue;
                }
                result.reason = "LM machine precision";
                break;
            }
            const Eigen::VectorXd js = J * step;
            const double predicted = -r.dot(js) - 0.5 * js.squaredNorm();
            if (evaluate(layout, trial, Pass::Trial, triplets)) {
                const double next = 0.5 * trial.squaredNorm();
                if (trial.cwiseAbs().maxCoeff() <= options.residualTol) {
                    result.finalCost = next;
                    result.finished = true;
                    break;
                }
                const double gain = predicted > 0 ? (cost-next)/predicted : 0.0;
                if (gain > 1e-4 && next < cost) {
                    if (gain > .75) lambda = std::max(1e-16, lambda * .25);
                    else if (gain < .25) lambda *= 2.;
                    stagnant = cost-next <= cost*1e-12 ? stagnant+1 : 0;
                    r.swap(trial);
                    result.finalCost = cost = next;
                    if (stagnant >= 3) {
                        result.reason = "LM stagnation";
                        break;
                    }
                    triplets.clear();
                    if (!evaluate(layout, r, Pass::Accepted, triplets)) {
                        result.reason = "LM derivative failed";
                        restore();
                        return result;
                    }
                    continue;
                }
            }
            for (int j = 0; j < n; ++j) *layout.unknowns[j] = xBase[j];
            lambda *= 10.;
            if (lambda > 1e12) {
                result.reason = "LM rejected steps";
                break;
            }
            continue;
        }
        if (!impl_->matches(J)) {
            qr.analyzePattern(J);
            impl_->outer.assign(J.outerIndexPtr(), J.outerIndexPtr() + J.outerSize() + 1);
            impl_->inner.assign(J.innerIndexPtr(), J.innerIndexPtr() + J.nonZeros());
            ++result.patternAnalyses;
        }
        qr.factorize(J);
        ++result.factorizations;
        if (qr.info() != Eigen::Success || qr.rank() < n) {
            impl_->outer.clear(); // Reanalyse after a failed or rank-deficient factorization.
            result.reason = "singular jacobian";
            break;
        }
        const Eigen::VectorXd dx = qr.solve(-r);
        if (qr.info() != Eigen::Success || !dx.allFinite()) {
            result.reason = "linear solve failed";
            break;
        }
        for (int j = 0; j < n; ++j) xBase[static_cast<size_t>(j)] = *layout.unknowns[static_cast<size_t>(j)];
        // Gauss–Newton 方向は ½‖r‖² の降下方向。Armijo 条件で歩幅を選ぶ。
        const double slope = - (J * dx).squaredNorm(); // Least-squares directional derivative
        double alpha = 1.0;
        bool accepted = false;
        for (int k = 0; k < options.maxBacktracks; ++k) {
            for (int j = 0; j < n; ++j) {
                *layout.unknowns[static_cast<size_t>(j)] = xBase[static_cast<size_t>(j)] + alpha * dx[j];
            }
            if (evaluate(layout, trial, Pass::Trial, triplets)) {
                const double trialCost = 0.5 * trial.squaredNorm();
                if (trialCost <= cost + 1e-4 * alpha * slope) {
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            for (int j = 0; j < n; ++j) *layout.unknowns[static_cast<size_t>(j)] = xBase[static_cast<size_t>(j)];
            result.reason = "line search failed";
            break;
        }
        ++result.iterations;
        if (trial.cwiseAbs().maxCoeff() <= options.residualTol) {
            // 収束した点ではヤコビアンを使わない。残差は歩幅の判定で求めた値と同じ。
            r = trial;
            result.finalCost = 0.5 * r.squaredNorm();
            result.finished = true;
            break;
        }
        // No pressure, temperature or control update intervenes here.
        r.swap(trial);
        triplets.clear();
        if (!evaluate(layout, r, Pass::Accepted, triplets)) {
            result.reason = "evaluation failed";
            break;
        }
        cost = 0.5 * r.squaredNorm();
        result.finalCost = cost;
    }
    if (!result.finished && r.size() > 0 && r.cwiseAbs().maxCoeff() <= options.residualTol) {
        result.finished = true;
    }
    if (diagnostics) {
        Eigen::VectorXd actual;
        Entries unused;
        if (evaluate(layout, actual, Pass::Trial, unused))
            result.diagnosticResidual = actual.cwiseAbs().maxCoeff();
        if (options.damped && !probing) {
            std::cerr << std::setprecision(17) << "LM_PROBE|" << result.finished
                      << "|" << result.iterations << "|" << result.diagnosticResidual
                      << "|" << options.residualTol << "|" << lambda << "|"
                      << (result.reason[0] ? result.reason : "iteration_limit_or_success");
            if (!result.finished) {
                std::vector<double> best(static_cast<size_t>(n));
                for (int j=0;j<n;++j) best[j]=*layout.unknowns[j];
                PressureNewtonOptions more=options;
                more.beforeFailureRestore = {};
                more.maxIterations=1000; // research only; original trial/result unchanged
                probing=true;
                restore();
                const auto fromInitial=solve(more);
                for (int j=0;j<n;++j) *layout.unknowns[j]=best[j];
                const auto fromBest=solve(more);
                for (int j=0;j<n;++j) *layout.unknowns[j]=best[j];
                probing=false;
                for (const auto& probe : {fromInitial,fromBest})
                    std::cerr << "|" << probe.finished << "|" << probe.iterations
                              << "|" << probe.diagnosticResidual << "|"
                              << (probe.reason[0] ? probe.reason : "iteration_limit_or_success");
                // Diagnostic only: is a strictly better represented pressure
                // available among adjacent floating-point values?
                Eigen::VectorXd neighborResidual;
                Entries neighborEntries;
                evaluate(layout, neighborResidual, Pass::Initial, neighborEntries);
                double neighborMax=neighborResidual.cwiseAbs().maxCoeff();
                Eigen::VectorXd ulpBound=Eigen::VectorXd::Zero(layout.numResiduals);
                for (const auto& entry : neighborEntries) {
                    const double x=*layout.unknowns[entry.col()];
                    const double ulp=std::abs(std::nextafter(x,INFINITY)-x);
                    ulpBound[entry.row()]+=std::abs(entry.value())*ulp;
                }
                int neighborMoves=0;
                for (int sweep=0;sweep<8 && neighborMax>options.residualTol;++sweep) {
                    int winner=-1;
                    double winnerValue=0., nextMax=neighborMax;
                    double nextCost=neighborResidual.squaredNorm();
                    for (int j=0;j<n;++j) {
                        double& x=*layout.unknowns[j];
                        const double saved=x;
                        for (double direction : {-INFINITY, INFINITY}) {
                            x=std::nextafter(saved,direction);
                            if (evaluate(layout,trial,Pass::Trial,neighborEntries)) {
                                const double nr=trial.cwiseAbs().maxCoeff(), nc=trial.squaredNorm();
                                if (nr<nextMax || (nr==nextMax && nc<nextCost)) {
                                    winner=j;winnerValue=x;nextMax=nr;nextCost=nc;
                                }
                            }
                        }
                        x=saved;
                    }
                    if (winner<0) break;
                    *layout.unknowns[winner]=winnerValue;
                    ++neighborMoves;
                    evaluate(layout,neighborResidual,Pass::Trial,neighborEntries);
                    neighborMax=neighborResidual.cwiseAbs().maxCoeff();
                }
                std::cerr << "|" << neighborMax << "|" << neighborMoves
                          << "|" << ulpBound.cwiseAbs().maxCoeff();
                for (int j=0;j<n;++j) *layout.unknowns[j]=best[j];
            }
            std::cerr << "\n";
        }
    }
    if (!result.finished) {
        if (result.reason[0] == '\0') result.reason = "max iterations";
        if (options.beforeFailureRestore) options.beforeFailureRestore();
        restore();
    }
    return result;
}

} // namespace ventilation
