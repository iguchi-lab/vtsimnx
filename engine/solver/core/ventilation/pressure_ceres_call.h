#pragma once

#include "core/ventilation/pressure_search_summary.h"
#include <ceres/ceres.h>
#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace ventilation {

inline PressureSearchSummary pressureSearchSummary(const ceres::Solver::Summary& source) {
    PressureSearchSummary result;
    switch (source.termination_type) {
        case ceres::CONVERGENCE: result.termination_type = PressureTermination::Converged; break;
        case ceres::NO_CONVERGENCE: result.termination_type = PressureTermination::NoConvergence; break;
        case ceres::FAILURE: result.termination_type = PressureTermination::Failure; break;
        case ceres::USER_SUCCESS: result.termination_type = PressureTermination::UserSuccess; break;
        case ceres::USER_FAILURE: result.termination_type = PressureTermination::UserFailure; break;
        default: result.termination_type = PressureTermination::Unknown; break;
    }
    result.termination_code = static_cast<int>(source.termination_type);
    result.initial_cost = source.initial_cost;
    result.final_cost = source.final_cost;
    result.num_successful_steps = source.num_successful_steps;
    result.iteration_count = source.iterations.size();
    return result;
}

// All trials for one pressure solve are dispatched synchronously on its
// calling thread. Count dispatches, including unsuccessful and zero-step ones.
inline thread_local std::size_t pressureCeresDispatches = 0;

// These inner solves use one contiguous pressure vector. Sort its scalar
// blocks by index, independent of Ceres enumeration and the vector base.
// Mixed opening solves with a second vector do not use inner iterations.
// Each singleton is an independent set by construction.
inline std::shared_ptr<ceres::ParameterBlockOrdering> pressureInnerOrdering(
    const ceres::Problem& problem) {
    auto order = std::make_shared<ceres::ParameterBlockOrdering>();
    std::vector<double*> blocks;
    problem.GetParameterBlocks(&blocks);
    std::sort(blocks.begin(), blocks.end(), std::less<double*>{});
    int group = 0;
    for (double* block : blocks) order->AddElementToGroup(block, group++);
    return order;
}

inline void solveWithCeres(const ceres::Solver::Options& options,
                           ceres::Problem* problem, ceres::Solver::Summary* summary) {
    ++pressureCeresDispatches;
    if (options.use_inner_iterations && !options.inner_iteration_ordering) {
        auto stable = options;
        stable.inner_iteration_ordering = pressureInnerOrdering(*problem);
        ceres::Solve(stable, problem, summary);
        return;
    }
    ceres::Solve(options, problem, summary);
}

} // namespace ventilation
