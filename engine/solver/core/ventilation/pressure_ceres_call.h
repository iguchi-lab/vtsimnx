#pragma once

#include <ceres/ceres.h>
#include <cstddef>
#include <memory>
#include <vector>

namespace ventilation {

// All trials for one pressure solve are dispatched synchronously on its
// calling thread. Count dispatches, including unsuccessful and zero-step ones.
inline thread_local std::size_t pressureCeresDispatches = 0;

// One block per group fixes the inner sweep order even when allocation
// addresses change. Each singleton is an independent set by construction.
inline std::shared_ptr<ceres::ParameterBlockOrdering> pressureInnerOrdering(
    const ceres::Problem& problem) {
    auto order = std::make_shared<ceres::ParameterBlockOrdering>();
    std::vector<double*> blocks;
    problem.GetParameterBlocks(&blocks);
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
