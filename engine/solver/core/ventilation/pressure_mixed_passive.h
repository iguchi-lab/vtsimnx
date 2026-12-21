#pragma once

#include "core/ventilation/pressure_newton.h"
#include <cstddef>
#include <vector>

namespace ventilation {

// P/Q model for monotone passive branches. The unknown v is Q/K for the
// current flow direction. Both the small-pressure linear law and the power
// law are inverted exactly; no new smoothing or altered constitutive law.
// Mass ratios convert Q into the original solver's normalized mass flow.
struct MixedPassiveBranch {
    std::size_t source, target;
    double sourceHead, targetHead; // subtract hydrostatic head from pressure
    double coefficientPositive, coefficientNegative;
    double massRatioPositive, massRatioNegative;
    double inverseExponent;
};
struct MixedPassiveProblem {
    std::vector<double> pressures;
    std::vector<bool> fixed;
    std::vector<double> fixedBalance; // outgoing minus incoming fixed flow (or mass/rho0)
    std::vector<MixedPassiveBranch> branches;
    double linearLimit = 0.;
};
struct MixedPassiveResult {
    bool eligible = false; // fixed pressure in each pressure-dependent component
    PressureNewtonResult solve;
    std::vector<double> pressures; // only returned on strict mixed convergence
};

// Only a search candidate. Callers MUST independently recalculate all flows
// from the original constitutive laws, check the strict original pressure
// residual and the existing physical gate before committing the candidate.
MixedPassiveResult solveMixedPassivePressure(const MixedPassiveProblem& problem,
                                              double residualTol,
                                              std::size_t maxIterations);
} // namespace ventilation
