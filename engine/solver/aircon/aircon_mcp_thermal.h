#pragma once

// Experimental bridge from a prepared, unconstrained sensible thermal system
// to the bounded MCP. No graph mutation, no additional numerical backend.
// Caller must supply physical coil heat-input rows (B) and room observation
// rows (S) of the ALL-FREE, fixed-flow heat-balance matrix. Not for product
// RAC/duct capacity laws, humidity-dependent flow or duration constraints.
#include "aircon/aircon_mcp_reference.h"
#include "core/thermal/thermal_direct_internal.h"
#include <limits>
#include <ostream>

namespace AirconMcpReference {

enum class Method { Newton, Coordinate };
struct Control {
    int coilRow, roomRow;
    double heatSet, coolSet, heatMax, coolMax, initial;
};

struct ThermalResult {
    Result control;
    std::vector<double> temperatures;
    int thermalRhs = 0;
    bool converged = false;
};

inline bool claimControlRow(std::vector<bool>& used, int row) {
    if (row < 0 || static_cast<size_t>(row) >= used.size() || used[row]) return false;
    used[row] = true;
    return true;
}

// A_internal and b_internal are the signed existing DirectT matrix; a
// positive physical heat input means a negative RHS increment at the coil.
// Factorize it once using the production thermal solver, solve the base RHS
// and one unit heat RHS per controller, then solve the final balance RHS.
// Only the k-by-k room response is retained, not a dense n-by-n inverse.
inline ThermalResult solveThermal(
        const ThermalSolverLinearDirect::detail::LinearSystem& system,
        ThermalSolverLinearDirect::detail::DirectTSolverContext& factor,
        const std::vector<Control>& controls, Method method,
        const SimulationConstants& constants, std::ostream& log,
        double toleranceW = 1e-7, int maxIterations = 40) {
    using namespace ThermalSolverLinearDirect::detail;
    ThermalResult out;
    const double linearTolerance = effectiveThermalLinearResidualRelativeTolerance(constants);
    const auto n = system.b.size();
    const auto k = static_cast<Eigen::Index>(controls.size());
    if (!constants.temperatureCalc || constants.needsCoupledHumidity() ||
        !n || !k || n > static_cast<size_t>(std::numeric_limits<int>::max()) ||
        !(linearTolerance > 0.) || !std::isfinite(linearTolerance) ||
        system.A.size() != n || system.colIndices.size() != n ||
        system.unconstrainedRows.size() != n ||
        std::any_of(system.unconstrainedRows.begin(), system.unconstrainedRows.end(),
                    [](bool v) { return v; })) return out;
    std::vector<bool> coils(n), rooms(n);
    Eigen::VectorXd th(k), tc(k), h(k), c(k), initial(k);
    for (Eigen::Index i = 0; i < k; ++i) {
        const Control& u = controls[static_cast<size_t>(i)];
        if (!claimControlRow(coils, u.coilRow) || !claimControlRow(rooms, u.roomRow)) return out;
        th[i] = u.heatSet; tc[i] = u.coolSet;
        h[i] = u.heatMax; c[i] = u.coolMax; initial[i] = u.initial;
    }

    out.temperatures.resize(n);
    std::string label;
    ++out.thermalRhs;
    if (!solveSparseDirect(factor, system, out.temperatures, linearTolerance, log, label))
        return out;
    Eigen::VectorXd freeT(k);
    Eigen::MatrixXd response(k,k);
    // Observe the same rooms, in controller order, on every RHS.
    const auto observe = [&](Eigen::Ref<Eigen::VectorXd> column) {
        for (Eigen::Index i = 0; i < k; ++i)
            column[i] = out.temperatures[controls[static_cast<size_t>(i)].roomRow];
    };
    observe(freeT);
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n));
    const auto cached = [&] {
        ++out.thermalRhs;
        return solveWithCachedFactorization(factor, rhs, out.temperatures,
                                            linearTolerance, log, label);
    };
    for (Eigen::Index j = 0; j < k; ++j) {
        const int row = controls[static_cast<size_t>(j)].coilRow;
        rhs[row] = -1.;
        if (!cached()) return out;
        rhs[row] = 0.;
        observe(response.col(j));
    }
    out.control = method == Method::Coordinate
        ? solveCoordinate(freeT,response,th,tc,h,c,initial,toleranceW,maxIterations)
        : solve(freeT,response,th,tc,h,c,initial,toleranceW,maxIterations);
    if (!out.control.converged) return out;

    rhs = Eigen::Map<const Eigen::VectorXd>(system.b.data(), static_cast<Eigen::Index>(n));
    for (Eigen::Index j = 0; j < k; ++j)
        rhs[controls[static_cast<size_t>(j)].coilRow] -= out.control.loadW[j];
    if (!cached()) return out;

    // Every returned final balance gets the same existing scaled linear
    // residual test, even if the cached solver would skip this check.
    const Eigen::Map<const Eigen::VectorXd> temperature(out.temperatures.data(),
                                                       static_cast<Eigen::Index>(n));
    const Eigen::VectorXd balance = factor.sparseLu.A * temperature - rhs;
    const double bound = std::max(1., rhs.cwiseAbs().maxCoeff()) * linearTolerance * 10.;
    if (!balance.allFinite() || balance.cwiseAbs().maxCoeff() > bound) return out;
    Eigen::VectorXd roomT(k);
    observe(roomT);
    const Eigen::VectorXd r = residual(out.control.loadW, roomT, th, tc, h, c,
                                       response.diagonal().cwiseInverse(), response);
    out.converged = r.allFinite() && r.lpNorm<Eigen::Infinity>() <= toleranceW;
    return out;
}
} // namespace AirconMcpReference
