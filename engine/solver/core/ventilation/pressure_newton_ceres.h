#pragma once

#include "core/ventilation/pressure_newton.h"
#include <ceres/ceres.h>

namespace ventilation {

// Only this adapter enumerates Ceres blocks. The solver retains no Ceres types.
// The Problem must outlive the returned view and every cache built from it.
inline PressureNewtonProblem pressureNewtonView(ceres::Problem& problem) {
    PressureNewtonProblem view;
    std::vector<double*> parameters;
    problem.GetParameterBlocks(&parameters);
    for (double* p : parameters)
        view.parameters.push_back({p, problem.ParameterBlockSize(p),
                                   problem.IsParameterBlockConstant(p)});
    std::vector<ceres::ResidualBlockId> ids;
    problem.GetResidualBlocks(&ids);
    view.residuals.reserve(ids.size());
    for (auto id : ids) {
        PressureNewtonResidual residual;
        const auto* cost = problem.GetCostFunctionForResidualBlock(id);
        residual.size = cost->num_residuals();
        problem.GetParameterBlocksForResidualBlock(id, &residual.parameters);
        residual.evaluate = [cost](double const* const* p, double* r, double** j) {
            return cost->Evaluate(p, r, j);
        };
        residual.balance = dynamic_cast<const NewtonBalance*>(cost);
        residual.hasLoss = problem.GetLossFunctionForResidualBlock(id) != nullptr;
        view.residuals.push_back(std::move(residual));
    }
    return view;
}

inline PressureNewtonResult solvePressureNewton(ceres::Problem& problem,
                                                const PressureNewtonOptions& options) {
    return solvePressureNewton(pressureNewtonView(problem), options);
}

} // namespace ventilation
