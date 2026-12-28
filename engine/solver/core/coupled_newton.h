#pragma once

#include <Eigen/LU>
#include <cmath>

namespace coupled_solver::newton {

// Solve J d = -r. The caller supplies the complete reduced system, which
// can be smaller than the trial state during pressure initialization.
inline Eigen::VectorXd direction(const Eigen::MatrixXd& jac, const Eigen::VectorXd& residual) {
    const Eigen::PartialPivLU<Eigen::MatrixXd> partial(jac);
    const auto pivots = partial.matrixLU().diagonal().cwiseAbs();
    const double largest = pivots.maxCoeff();
    if (std::isfinite(largest) && pivots.minCoeff() > 1e-13 * largest) {
        Eigen::VectorXd step = partial.solve(-residual);
        if (step.allFinite()) return step;
    }
    // Partial pivoting cannot establish rank. Check before declaring failure.
    const Eigen::FullPivLU<Eigen::MatrixXd> full(jac);
    if (!full.isInvertible()) return {};
    return full.solve(-residual);
}

// Each probe starts from the same state. The caller can project the trial
// point and accepts it only after evaluating the applicable residual.
template<class Accept>
bool backtrack(Eigen::VectorXd& y, const Eigen::VectorXd& d, Accept accept) {
    Eigen::VectorXd candidate(y.size());
    for (double scale = 1.; scale >= 1./65536; scale *= 0.5) {
        candidate.head(d.size()) = y.head(d.size()) + scale*d;
        const auto fixed = y.size()-d.size();
        if (fixed) candidate.tail(fixed) = y.tail(fixed);
        if (!accept(candidate)) continue;
        y.swap(candidate);
        return true;
    }
    return false;
}

} // namespace coupled_solver::newton
