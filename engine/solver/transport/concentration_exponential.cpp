#include "transport/concentration_exponential.h"

#include <algorithm>
#include <cmath>
#include <Eigen/SparseCore>
#include <unsupported/Eigen/MatrixFunctions>

namespace transport::concentration_exp {

Eigen::MatrixXd augmentedExponential(const Eigen::MatrixXd& A, const Eigen::VectorXd& b, double dt) {
    const Eigen::Index n = A.rows();
    Eigen::MatrixXd M = Eigen::MatrixXd::Zero(n + 1, n + 1);
    M.topLeftCorner(n, n) = A * dt;
    M.topRightCorner(n, 1) = b * dt;
    return M.exp();
}

Eigen::VectorXd applyAugmented(const Eigen::MatrixXd& E, const Eigen::VectorXd& c0) {
    const Eigen::Index n = c0.size();
    return E.topLeftCorner(n, n) * c0 + E.topRightCorner(n, 1);
}

bool advanceKrylov(const Eigen::MatrixXd& A,
                   const Eigen::VectorXd& b,
                   const Eigen::VectorXd& c0,
                   double dt,
                   Eigen::VectorXd& out,
                   int basisSize,
                   double relTol) {
    const Eigen::Index n = c0.size();
    // 換気回路網の A は疎なので、作用は疎行列で計算する。
    const Eigen::SparseMatrix<double> As = A.sparseView();
    // 拡大ベクトル u = [c; s]。拡大行列の作用は [A c + b s; 0]。
    auto apply = [&](const Eigen::VectorXd& u) {
        Eigen::VectorXd r(n + 1);
        r.head(n) = As * u.head(n) + b * u[n];
        r[n] = 0.0;
        return r;
    };
    Eigen::VectorXd w(n + 1);
    w.head(n) = c0;
    w[n] = 1.0;

    const int m = static_cast<int>(std::min<Eigen::Index>(basisSize, n + 1));
    const double normA = std::max(A.cwiseAbs().rowwise().sum().maxCoeff(), b.cwiseAbs().maxCoeff());
    double t = 0.0;
    double tau = (normA > 0.0) ? std::min(dt, 10.0 / normA) : dt;
    int guard = 0;
    while (t < dt) {
        if (++guard > 100000) return false;
        tau = std::min(tau, dt - t);
        const double beta = w.norm();
        if (!(beta > 0.0)) break;

        Eigen::MatrixXd V(n + 1, m + 1);
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(m + 1, m);
        V.col(0) = w / beta;
        int k = m;
        bool happy = false;
        for (int j = 0; j < m; ++j) {
            Eigen::VectorXd p = apply(V.col(j));
            for (int i = 0; i <= j; ++i) {
                H(i, j) = V.col(i).dot(p);
                p -= H(i, j) * V.col(i);
            }
            const double h = p.norm();
            H(j + 1, j) = h;
            if (h <= 1e-14 * beta) {
                k = j + 1;
                happy = true;
                break;
            }
            V.col(j + 1) = p / h;
        }

        // 基底は幅によらないので、誤差が大きければ幅だけを半分にして小さな指数を計算し直す。
        for (int retry = 0;; ++retry) {
            const Eigen::MatrixXd F = (H.topLeftCorner(k, k) * tau).exp();
            const double err = happy ? 0.0 : beta * std::abs(H(k, k - 1) * tau * F(k - 1, 0));
            if (happy || err <= relTol * beta || retry > 60) {
                w = beta * (V.leftCols(k) * F.col(0));
                if (!w.allFinite()) return false;
                t += tau;
                if (err < 0.1 * relTol * beta) tau *= 2.0;
                break;
            }
            tau *= 0.5;
        }
    }
    out = w.head(n);
    return out.allFinite();
}

} // namespace transport::concentration_exp
