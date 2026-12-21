#include "core/ventilation/pressure_newton.h"
#include <cmath>
#include <iostream>

// This target compiles pressure_newton.cpp and links Eigen only, not vtsimnx_core
// or Ceres. The expected solution comes from two independent linear equations.
int main() {
    using namespace ventilation;
    int failures = 0;
    auto check = [&](bool ok, const char* label) {
        if (!ok) { ++failures; std::cerr << label << '\n'; }
    };
    double x = 0., y = 0., fixed = 4.;
    PressureNewtonProblem problem;
    problem.parameters = {{&x}, {&y}, {&fixed, 1, true}};
    PressureNewtonResidual residual;
    residual.size = 2;
    residual.parameters = {&x, &y, &fixed};
    residual.evaluate = [](double const* const* p, double* r, double** j) {
        r[0] = p[0][0] + p[1][0] - p[2][0];
        r[1] = 2. * p[0][0] - p[1][0] - 2.;
        if (j) {
            if (j[0]) { j[0][0] = 1.; j[0][1] = 2.; }
            if (j[1]) { j[1][0] = 1.; j[1][1] = -1.; }
            if (j[2]) { j[2][0] = -1.; j[2][1] = 0.; }
        }
        return true;
    };
    problem.residuals.push_back(residual);
    PressureNewtonOptions options;
    options.residualTol = 1e-13;
    for (bool damped : {false, true}) {
        x = y = 0.;
        options.damped = damped;
        PressureNewtonCache cache(problem);
        const auto result = cache.solve(options);
        check(result.usable && result.finished, "independent linear solve");
        check(std::abs(x - 2.) < 1e-12 && std::abs(y - 2.) < 1e-12 && fixed == 4.,
              "known solution and fixed boundary");
        x = y = 0.;
        const auto repeated = cache.solve(options);
        check(repeated.finished && repeated.reusedLayout, "same layout reuse");
        x = 7.; y = -3.;
        auto limited = options;
        limited.maxIterations = 0;
        const auto failed = cache.solve(limited);
        check(!failed.finished && x == 7. && y == -3. && fixed == 4., "failure restores all unknowns");
    }
    problem.residuals[0].hasLoss = true;
    check(!solvePressureNewton(problem, options).usable, "unsupported loss rejected");
    problem.residuals[0].hasLoss = false;
    problem.parameters[0].size = 2;
    check(!solvePressureNewton(problem, options).usable, "non-scalar parameter rejected");
    double q=1.;
    PressureNewtonProblem quadratic;
    quadratic.parameters={{&q}};
    PressureNewtonResidual square;
    square.size=1;square.parameters={&q};
    square.evaluate=[](double const* const* p,double* r,double** j) {
        r[0]=p[0][0]*p[0][0]-2.;
        if (j && j[0]) j[0][0]=2.*p[0][0];
        return true;
    };
    quadratic.residuals.push_back(square);
    PressureNewtonOptions one;
    one.damped=true;one.maxIterations=1;one.residualTol=1e-13;
    auto failed=solvePressureNewton(quadratic,one);
    check(!failed.finished && !failed.candidateRetained && q==1.,"default failure restores nonlinear trial");
    one.retainFailedCandidate=true;
    auto retained=solvePressureNewton(quadratic,one);
    check(!retained.finished && retained.candidateRetained && std::abs(q-1.5)<1e-15,
          "retained candidate is not strict convergence or physical acceptance");
    check(std::abs(q*q-2.)>one.residualTol,"strict tolerance remains unchanged");
    one.retainFailedCandidate=false;
    const auto retry=solvePressureNewton(quadratic,one);
    check(!retry.finished && !retry.candidateRetained && q==1.5,
          "default rollback remains enabled on subsequent calls");
    return failures ? 1 : 0;
}
