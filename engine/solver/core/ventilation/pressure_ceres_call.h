#pragma once

#include <ceres/ceres.h>
#include <cstddef>

namespace ventilation {

// All trials for one pressure solve are dispatched synchronously on its
// calling thread. Count dispatches, including unsuccessful and zero-step ones.
inline thread_local std::size_t pressureCeresDispatches = 0;

inline void solveWithCeres(const ceres::Solver::Options& options,
                           ceres::Problem* problem, ceres::Solver::Summary* summary) {
    ++pressureCeresDispatches;
    ceres::Solve(options, problem, summary);
}

} // namespace ventilation
