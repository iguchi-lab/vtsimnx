#include "core/ventilation/pressure_direct.h"
#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <Eigen/SparseLU>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <vector>

namespace ventilation {
PressureMethod pressureMethodFromEnvironment() {
    const char* raw = std::getenv("VTSIMNX_PRESSURE_LINEAR");
    const std::string_view method = raw ? raw : "";
    if (method == "dense_lu") return PressureMethod::DenseLU;
    if (method == "dense_ldlt") return PressureMethod::DenseLDLT;
    if (method == "sparse_lu") return PressureMethod::SparseLU;
    return PressureMethod::SparseQR;
}

struct PressureDirect::Impl {
    Eigen::SparseLU<Eigen::SparseMatrix<double>> lu;
    std::vector<int> outer, inner;
};

PressureDirect::PressureDirect() = default;
PressureDirect::~PressureDirect() = default;

bool PressureDirect::solve(PressureMethod method, const Eigen::SparseMatrix<double>& j,
                           const Eigen::VectorXd& r, Eigen::VectorXd& dx,
                           PressureLinearStats& stats) {
    if (method == PressureMethod::SparseQR) return false;
    if (j.rows() != j.cols()) {
        ++stats.rectangular;
        return false;
    }
    if (!j.isCompressed() || !j.nonZeros() || r.size() != j.rows()) return false;
    if (method == PressureMethod::SparseLU) {
        if (!impl_) impl_ = std::make_unique<Impl>();
        auto& s = *impl_;
        if (s.outer.size() != static_cast<std::size_t>(j.outerSize()+1) ||
            s.inner.size() != static_cast<std::size_t>(j.nonZeros()) ||
            !std::equal(s.outer.begin(), s.outer.end(), j.outerIndexPtr()) ||
            !std::equal(s.inner.begin(), s.inner.end(), j.innerIndexPtr())) {
            s.lu.analyzePattern(j);
            s.outer.assign(j.outerIndexPtr(), j.outerIndexPtr()+j.outerSize()+1);
            s.inner.assign(j.innerIndexPtr(), j.innerIndexPtr()+j.nonZeros());
        }
        s.lu.factorize(j);
        if (s.lu.info() != Eigen::Success) {
            s.outer.clear();
            return false;
        }
        dx = s.lu.solve(-r);
        if (s.lu.info() != Eigen::Success) return false;
    } else {
        // Bound dense allocations on large networks.
        if (j.rows() > 256) return false;
        const Eigen::MatrixXd a(j);
        const double cut = std::numeric_limits<double>::epsilon() * j.rows() * a.cwiseAbs().maxCoeff();
        if (method == PressureMethod::DenseLU) {
            Eigen::PartialPivLU<Eigen::MatrixXd> lu(a);
            if (!(lu.matrixLU().diagonal().cwiseAbs().minCoeff() > cut)) return false;
            dx = lu.solve(-r);
        } else {
            if (!(a.array() == a.transpose().array()).all()) {
                ++stats.asymmetric;
                return false;
            }
            Eigen::LDLT<Eigen::MatrixXd> ldlt(a);
            if (ldlt.info() != Eigen::Success ||
                !(ldlt.isPositive() || ldlt.isNegative()) ||
                !(ldlt.vectorD().cwiseAbs().minCoeff() > cut)) return false;
            dx = ldlt.solve(-r);
        }
    }
    // Recheck the original linear system; nonlinear acceptance is unchanged.
    return dx.allFinite() && (j * dx + r).lpNorm<Eigen::Infinity>() <=
        1e-9 * r.lpNorm<Eigen::Infinity>();
}
} // namespace ventilation
