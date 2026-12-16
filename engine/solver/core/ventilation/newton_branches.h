#pragma once

#include <ceres/cost_function.h>
#include <unordered_map>
#include <vector>

namespace ventilation {

// Built once in Newton's fixed block order. No storage is shared with Ceres.
struct BranchValue {
    double flow, derivative;
};

struct BranchBinding {
    int slot;
    const double* source;
    const double* target;
    const void* densities;
    bool mass;
};
using BranchRegistry = std::unordered_map<const void*, BranchBinding>;

class NewtonBalance : public ceres::CostFunction {
public:
    // 0: independent, positive: produce, negative: consume. Slots are 1-based.
    virtual std::vector<int> bindBranches(BranchRegistry& registry,
                                         const std::vector<double*>& parameters) const = 0;
    virtual bool evaluateNewton(double const* const* parameters, double* residuals,
                                double** jacobians, const int* slots, BranchValue* values) const = 0;
};

} // namespace ventilation
