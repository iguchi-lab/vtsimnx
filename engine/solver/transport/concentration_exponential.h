#pragma once

#include <Eigen/Dense>

// 濃度の時間積分：dc/dt = A c + b を、区間内で A・b 一定として Δt だけ厳密に進める。
// c(Δt) = e^{AΔt} c0 + Δt φ1(AΔt) b。拡大行列 [[A, b], [0, 0]] の指数で計算する。
namespace transport::concentration_exp {

// 節点数がこれ以下なら密行列の指数（スケーリング・二乗法と Padé 近似）、超えたら Krylov 法。
inline constexpr int kDenseLimit = 30;

// 拡大行列の指数 E = exp([[A Δt, b Δt], [0, 0]])。c(Δt) = E.topLeft · c0 + E.topRight。
Eigen::MatrixXd augmentedExponential(const Eigen::MatrixXd& A, const Eigen::VectorXd& b, double dt);

// augmentedExponential の結果で c0 を進める。
Eigen::VectorXd applyAugmented(const Eigen::MatrixXd& E, const Eigen::VectorXd& c0);

// Krylov（Arnoldi）法で exp(拡大行列 Δt)·[c0; 1] を求める。小区間に分け、
// 各区間で事後誤差を見て幅を半分にする。失敗（非有限）なら false。
bool advanceKrylov(const Eigen::MatrixXd& A,
                   const Eigen::VectorXd& b,
                   const Eigen::VectorXd& c0,
                   double dt,
                   Eigen::VectorXd& out,
                   int basisSize = 30,
                   double relTol = 1e-12);

} // namespace transport::concentration_exp
