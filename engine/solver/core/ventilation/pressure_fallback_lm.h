#pragma once

#include "core/ventilation/pressure_newton.h"
#include "core/ventilation/pressure_search_summary.h"
#include <algorithm>
#include <cmath>

namespace ventilation {

// Scalar native rows only. A search success is provisional until the caller
// checks the original flow laws (or accepts the aggregate as a seed only).
template<class Accept>
bool tryFallbackLm(const PressureNewtonProblem& problem, double tolerance,
                   std::size_t budget, PressureSearchSummary& summary, Accept accept) {
    summary = {};
    if (problem.parameters.empty() || !budget || !(tolerance > 0.0)) return false;
    std::vector<double> seed;
    seed.reserve(problem.parameters.size());
    for (const auto& p : problem.parameters) {
        if (!p.value || p.size != 1) return false;
        seed.push_back(*p.value);
    }
    PressureNewtonOptions options;
    options.residualTol = std::min(1e-13, 0.1 * tolerance);
    options.maxIterations = static_cast<int>(std::min<std::size_t>(100, budget));
    options.damped = true;
    const auto r = solvePressureNewton(problem, options);
    if (r.usable && r.finished && std::isfinite(r.finalCost) && accept()) {
        summary = {PressureTermination::Converged, r.finalCost};
        return true;
    }
    if (std::isfinite(r.initialCost)) summary = {PressureTermination::NoConvergence, r.initialCost};
    // Restore both pressure and auxiliary flow without invalidating row pointers.
    for (std::size_t i = 0; i < seed.size(); ++i) *problem.parameters[i].value = seed[i];
    return false;
}

} // namespace ventilation
