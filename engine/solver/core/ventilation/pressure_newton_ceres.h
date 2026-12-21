#pragma once

#include "core/ventilation/pressure_newton.h"
#include <ceres/ceres.h>
#include <stdexcept>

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

// Materialize a Ceres fallback from the exact native scalar rows, only when
// the native search cannot pass the shared physical gate. Capture the owned
// evaluator in each cost so the gauge target and row coefficients are not
// recomputed at a changed pressure. Non-owning graph/storage still outlive it.
class NativeScalarCeresCost : public ceres::CostFunction {
public:
    explicit NativeScalarCeresCost(PressureNewtonResidual row) : row_(std::move(row)) {
        set_num_residuals(row_.size);
        mutable_parameter_block_sizes()->assign(row_.parameters.size(), 1);
    }
    bool Evaluate(double const* const* p,double* r,double** j) const override {
        return row_.evaluate(p,r,j);
    }
protected:
    PressureNewtonResidual row_;
};

class NativeBalanceCeresCost final : public NativeScalarCeresCost, public NewtonBalance {
public:
    explicit NativeBalanceCeresCost(PressureNewtonResidual row) : NativeScalarCeresCost(std::move(row)) {}
    std::vector<int> bindBranches(BranchRegistry& registry,
                                  const std::vector<double*>& p) const override {
        return row_.balance->bindBranches(registry,p);
    }
    bool evaluateNewton(double const* const* p,double* r,double** j,
                        const int* slots,BranchValue* values) const override {
        return row_.balance->evaluateNewton(p,r,j,slots,values);
    }
};

inline std::unique_ptr<ceres::Problem> pressureCeresProblem(const PressureNewtonProblem& native) {
    auto problem=std::make_unique<ceres::Problem>();
    for (const auto& parameter:native.parameters) {
        if (parameter.size!=1) throw std::invalid_argument("non-scalar native pressure parameter");
        problem->AddParameterBlock(parameter.value,1);
        if (parameter.constant) problem->SetParameterBlockConstant(parameter.value);
    }
    for (const auto& row:native.residuals) {
        if (row.hasLoss) throw std::invalid_argument("native pressure loss unsupported");
        auto* cost=row.balance
            ? static_cast<ceres::CostFunction*>(new NativeBalanceCeresCost(row))
            : static_cast<ceres::CostFunction*>(new NativeScalarCeresCost(row));
        problem->AddResidualBlock(cost,nullptr,row.parameters);
    }
    return problem;
}

inline PressureNewtonResult solvePressureNewton(ceres::Problem& problem,
                                                const PressureNewtonOptions& options) {
    return solvePressureNewton(pressureNewtonView(problem), options);
}

} // namespace ventilation
