#pragma once
#include "core/ventilation/pressure_linear_stats.h"
#include <Eigen/SparseCore>
#include <memory>

namespace ventilation {
enum class PressureMethod { SparseQR, DenseLU, DenseLDLT, SparseLU };
PressureMethod pressureMethodFromEnvironment();

// For square pressure Jacobians only. False requests the original QR path.
class PressureDirect {
public:
    PressureDirect();
    ~PressureDirect();
    bool solve(PressureMethod method, const Eigen::SparseMatrix<double>& j,
               const Eigen::VectorXd& r, Eigen::VectorXd& dx, PressureLinearStats& stats);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace ventilation
