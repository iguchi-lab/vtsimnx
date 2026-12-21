#include "core/ventilation/pressure_mixed_passive.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

// Deliberately independent forward law; test the returned pressures, not
// the auxiliary flow unknowns or the residual reported by the mixed solver.
namespace {
double forward(const ventilation::MixedPassiveBranch& b,
               const std::vector<double>& p, double limit) {
    const double dp = (p[b.source]-b.sourceHead) - (p[b.target]-b.targetHead);
    const double k = dp >= 0. ? b.coefficientPositive*b.massRatioPositive
                              : b.coefficientNegative*b.massRatioNegative;
    const double exponent = 1./b.inverseExponent;
    return std::abs(dp) >= limit
        ? std::copysign(k*std::pow(std::abs(dp), exponent), dp)
        : k*std::pow(limit, exponent-1.)*dp;
}
}
int main() {
    using namespace ventilation;
    int failures = 0;
    auto check = [&](bool ok, const char* label) {
        if (!ok) { ++failures; std::cerr << label << '\n'; }
    };
    MixedPassiveProblem model;
    model.pressures = {0., -8., 5., 2.};
    model.fixed = {true, false, false, false};
    model.fixedBalance.resize(4);
    model.linearLimit = 1e-10;
    model.branches = {
        {0,1,0.,0.,.003,.003,1.,.94,1.5},
        {1,2,.3,.3,.006,.007,.94,1.1,2.},
        {2,3,.1,.3,.002,.004,1.1,.98,2.},
        {3,0,0.,0.,.005,.005,.98,1.,1.},
        {1,3,0.,0.,.002,.002,.94,.98,1.8}};
    for (const auto& expected : std::vector<std::vector<double>>{
            {0.,1.,-2.,3.}, {0.,-1.,2.,-3.},
            {0.,5e-11,-5e-11,0.}, {0.,0.,0.,0.}}) {
        std::fill(model.fixedBalance.begin(), model.fixedBalance.end(),0.);
        for (const auto& b : model.branches) {
            const double q = forward(b,expected,model.linearLimit);
            model.fixedBalance[b.source] -= q;
            model.fixedBalance[b.target] += q;
        }
        const auto before = model.pressures;
        auto r = solveMixedPassivePressure(model,1e-13,100);
        check(r.eligible && r.solve.finished, "mixed residual convergence");
        check(model.pressures==before, "immutable input");
        check(r.solve.iterations<=100, "bounded iterations");
        if (!r.solve.finished) continue;
        check(r.pressures[0] == 0., "fixed pressure");
        auto balance = model.fixedBalance;
        for (const auto& b : model.branches) {
            const double q = forward(b,r.pressures,model.linearLimit);
            balance[b.source] += q;
            balance[b.target] -= q;
        }
        for (std::size_t i=1;i<4;++i) {
            check(std::abs(balance[i])<=1e-10, "strict original continuity");
            check(std::abs(r.pressures[i]-expected[i])<1e-7, "independent known root");
        }
        model.pressures = r.pressures;
    }

    auto rejected = model;
    rejected.fixed.assign(4,false);
    check(!solveMixedPassivePressure(rejected,1e-13,100).eligible, "floating gauge rejected");
    rejected = model;
    rejected.branches[0].coefficientNegative = 0.;
    check(!solveMixedPassivePressure(rejected,1e-13,100).eligible, "zero coefficient rejected");
    rejected = model;
    rejected.branches[0].massRatioPositive = std::numeric_limits<double>::infinity();
    check(!solveMixedPassivePressure(rejected,1e-13,100).eligible, "nonfinite mass ratio rejected");
    check(!solveMixedPassivePressure(model,1e-13,0).eligible, "zero budget rejected");
    rejected = model;
    rejected.pressures = {0.,-15.,10.,5.};
    const auto before = rejected.pressures;
    auto partial = solveMixedPassivePressure(rejected,1e-13,1);
    check(partial.eligible && !partial.solve.finished && partial.pressures.empty(),
          "unfinished candidate not exposed");
    check(rejected.pressures==before, "failed trial leaves seed unchanged");
    return failures ? 1 : 0;
}
