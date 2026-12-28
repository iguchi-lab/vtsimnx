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

    // Two permitted steps solve x^2=2 only if Newton progress reaches LM.
    // The same strict target is used for both solvers; no failed candidate is
    // labeled converged, and ordinary callers retain their rollback contract.
    double q = 1.;
    PressureNewtonProblem nonlinear;
    nonlinear.parameters = {{&q}};
    PressureNewtonResidual quadratic;
    quadratic.size = 1;
    quadratic.parameters = {&q};
    quadratic.evaluate = [](double const* const* p, double* r, double** j) {
        r[0] = p[0][0]*p[0][0]-2.;
        if (j && j[0]) j[0][0] = 2.*p[0][0];
        return true;
    };
    nonlinear.residuals.push_back(quadratic);
    PressureNewtonOptions one;
    one.maxIterations = 1;
    one.residualTol = .01;
    const auto coldNewton = solvePressureNewton(nonlinear, one);
    check(!coldNewton.finished && !coldNewton.candidateRetained && q == 1.,
          "default Newton failure restores initial state");
    one.retainFailedCandidate = true;
    const auto seed = solvePressureNewton(nonlinear, one);
    check(!seed.finished && seed.candidateRetained && std::abs(q-1.5) < 1e-15,
          "unfinished improved Newton iterate retained explicitly");
    one.retainFailedCandidate = false;
    one.damped = true;
    const auto warm = solvePressureNewton(nonlinear, one);
    check(warm.finished && !warm.candidateRetained && std::abs(q*q-2.) <= one.residualTol,
          "LM continuation reaches unchanged strict target in remaining step");
    q = 1.;
    const auto coldLM = solvePressureNewton(nonlinear, one);
    check(!coldLM.finished && q == 1., "restarting LM loses useful Newton progress");
    q = 1.5;
    one.maxIterations = 0;
    const auto failedWarm = solvePressureNewton(nonlinear, one);
    check(!failedWarm.finished && q == 1.5, "failed LM restores its continuation seed");
    one.retainFailedCandidate = true;
    const auto unchanged = solvePressureNewton(nonlinear, one);
    check(!unchanged.candidateRetained && q == 1.5, "unimproved iterate is not retained");
    // An improved LM trial must not be labelled strict convergence merely
    // because the caller may decide to check its physical acceptability.
    q = 1.;
    one.maxIterations = 1;
    one.residualTol = 1e-13;
    const auto candidate = solvePressureNewton(nonlinear, one);
    check(!candidate.finished && candidate.candidateRetained &&
          candidate.finalCost < candidate.initialCost &&
          std::abs(q*q-2.) > one.residualTol,
          "improved refinement LM iterate remains strictly unfinished");
    q = 1.;
    one.retainFailedCandidate = false;
    const auto rejected = solvePressureNewton(nonlinear, one);
    check(!rejected.finished && !rejected.candidateRetained && q==1.,
          "default LM path still restores the original state");
    // Exercise the shared continuation policy independently of sparse QR.
    for (bool refine : {false, true}) for (int budget : {0, 7, 31, 160}) {
        int calls = 0;
        auto run = [&](const PressureNewtonOptions& stage) {
            const bool lm = calls++ == 1;
            check(stage.damped == lm && stage.residualTol == 1e-13, "strict stage target");
            check(stage.retainFailedCandidate == (lm == refine), "candidate ownership");
            check(stage.polishIterations == (lm && !refine ? 3 : 1), "polish window");
            const int available = lm ? budget - 30 : budget;
            check(stage.maxIterations == std::min(lm ? 100 : 30, available), "remaining budget");
            PressureNewtonResult result;
            result.usable = true;
            result.iterations = stage.maxIterations;
            return result;
        };
        const auto stages = solvePressureStages(run, budget, 1e-13, refine);
        check(calls == (budget > 30 ? 2 : 1) && stages.iterations == std::min(130, budget),
              "no extra LM budget");
    }
    // A usable trial residual with an invalid accepted derivative must not
    // become a retained LM candidate, even after reducing the cost.
    q = 1.;
    auto broken = nonlinear;
    broken.residuals.front().evaluate = [&](double const* const* p, double* r, double** j) {
        return (!j || q == 1.) && quadratic.evaluate(p, r, j);
    };
    one.retainFailedCandidate = true;
    const auto invalid = solvePressureNewton(broken, one);
    check(!invalid.finished && !invalid.candidateRetained && invalid.finalCost < invalid.initialCost &&
          q == 1., "invalid LM derivatives restore the initial pressure");

    // Nearly dependent pressure residuals: column-equilibrated damping can
    // leave the nonlinear weak mode unresolved until the final step.
    // Both variants have the same two-iteration cap and strict residual.
    double p1 = 1., p2 = 1.;
    PressureNewtonProblem weak;
    weak.parameters = {{&p1}, {&p2}};
    PressureNewtonResidual weakRow;
    weakRow.size = 2;
    weakRow.parameters = {&p1, &p2};
    weakRow.evaluate = [](double const* const* p, double* r, double** j) {
        constexpr double eps = 1e-6;
        const double a = p[0][0], b = p[1][0];
        r[0] = a+b-2.;
        r[1] = r[0]+eps*(b*b-2.);
        if (j) {
            if (j[0]) { j[0][0] = 1.; j[0][1] = 1.; }
            if (j[1]) { j[1][0] = 1.; j[1][1] = 1.+2.*eps*b; }
        }
        return true;
    };
    weak.residuals.push_back(weakRow);
    PressureNewtonOptions polish;
    polish.damped = true;
    polish.maxIterations = 2;
    polish.residualTol = 1e-8;
    const auto onePolish = solvePressureNewton(weak, polish);
    check(!onePolish.finished && p1 == 1. && p2 == 1., "one late polish misses strict weak-mode root and rolls back");
    polish.polishIterations = 2;
    const auto twoPolishes = solvePressureNewton(weak, polish);
    check(twoPolishes.finished && twoPolishes.iterations <= 2 &&
          std::abs(p1+p2-2.) <= polish.residualTol &&
          std::abs(p1+p2-2.+1e-6*(p2*p2-2.)) <= polish.residualTol,
          "two undamped late polishes reach the unchanged weak-mode residual target");

    // An early undamped factorization of a rank-deficient problem cannot
    // succeed. Fall back to damping without increasing the iteration budget.
    p1 = p2 = 0.;
    weak.residuals[0].evaluate = [](double const* const* p, double* r, double** j) {
        r[0] = r[1] = p[0][0]+p[1][0]-2.;
        if (j) for (int k=0;k<2;++k) if (j[k]) j[k][0] = j[k][1] = 1.;
        return true;
    };
    polish.maxIterations = polish.polishIterations = 3;
    polish.residualTol = 1e-3;
    const auto rankDeficient = solvePressureNewton(weak, polish);
    check(rankDeficient.finished && rankDeficient.factorizations <= 3 &&
          std::abs(p1+p2-2.) <= polish.residualTol,
          "rank-deficient early polish returns to damping");
    return failures ? 1 : 0;
}
