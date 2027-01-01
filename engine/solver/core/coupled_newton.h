#pragma once

#include <Eigen/LU>
#include <Eigen/QR>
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

// An intermediate flow switch can make the Newton Jacobian rank
// deficient. Equilibrate rows and columns, then form a recoverable
// least-squares direction. This does NOT establish a solution: the
// unscaled residual line search and final full-rank gate still apply.
inline Eigen::VectorXd recoveryDirection(const Eigen::MatrixXd& jac, const Eigen::VectorXd& residual,
                                         bool damp = false) {
    if (!jac.rows() || !jac.cols() || !jac.allFinite() || !residual.allFinite()) return {};
    Eigen::MatrixXd a=jac;
    Eigen::VectorXd rhs=-residual;
    for (Eigen::Index i=0;i<a.rows();++i) {
        const double scale=a.row(i).cwiseAbs().maxCoeff();
        if (scale>0.) { a.row(i)/=scale; rhs[i]/=scale; }
    }
    Eigen::VectorXd columns=Eigen::VectorXd::Ones(a.cols());
    for (Eigen::Index j=0;j<a.cols();++j) {
        const double scale=a.col(j).cwiseAbs().maxCoeff();
        if (scale>0.) { columns[j]=scale; a.col(j)/=scale; }
    }
    if (!rhs.allFinite()) return {};
    // In equilibrated coordinates minimize ||A d + r||² + 1e-4 ||d||²
    // with augmented QR, avoiding the squared conditioning of AᵀA.
    if (damp) {
        const auto rows=a.rows(), cols=a.cols();
        a.conservativeResize(rows+cols,cols);
        a.bottomRows(cols)=0.01*Eigen::MatrixXd::Identity(cols,cols);
        rhs.conservativeResize(rows+cols);
        rhs.tail(cols).setZero();
    }
    const Eigen::CompleteOrthogonalDecomposition<Eigen::MatrixXd> qr(a);
    if (!qr.rank()) return {};
    Eigen::VectorXd step=qr.solve(rhs).cwiseQuotient(columns);
    if (!step.allFinite()) return {};
    return step;
}

// Use the equilibrated residual gradient when a QR direction is not descending.
// It is a common least-squares descent direction, not a mode-specific fallback.
inline Eigen::VectorXd gradientDirection(const Eigen::MatrixXd& jac, const Eigen::VectorXd& residual) {
    if (!jac.rows() || !jac.cols() || !jac.allFinite() || !residual.allFinite()) return {};
    Eigen::MatrixXd a=jac;
    Eigen::VectorXd rhs=-residual;
    for (Eigen::Index i=0;i<a.rows();++i) {
        const double scale=a.row(i).cwiseAbs().maxCoeff();
        if (scale>0.) { a.row(i)/=scale; rhs[i]/=scale; }
    }
    Eigen::VectorXd columns=Eigen::VectorXd::Ones(a.cols());
    for (Eigen::Index j=0;j<a.cols();++j) {
        const double scale=a.col(j).cwiseAbs().maxCoeff();
        if (scale>0.) { columns[j]=scale; a.col(j)/=scale; }
    }
    Eigen::VectorXd step=(a.transpose()*rhs).cwiseQuotient(columns);
    if (!step.allFinite()) return {};
    const double scale=step.cwiseAbs().maxCoeff();
    if (!(scale>0.) || !std::isfinite(scale)) return {};
    return step/scale;
}

// A Newton direction predicts a residual reduction proportional to its
// step length. Demand a small fraction of that decrease rather than
// accepting an almost unchanged residual at a flow-direction reversal.
inline bool sufficientDecrease(double previous, double next, double scale) {
    return next < (1. - 1e-3*scale)*previous;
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
        if (!accept(candidate,scale)) continue;
        y.swap(candidate);
        return true;
    }
    return false;
}

} // namespace coupled_solver::newton
