#include "core/ventilation/pressure_mixed_passive.h"

#include <algorithm>
#include <cmath>
#include <queue>
#include <utility>

namespace ventilation {
namespace {
bool positive(double x) { return std::isfinite(x) && x > 0.; }

double normalizedFlow(double dp, double exponent, double limit, double linearFlow) {
    const double magnitude = std::abs(dp);
    return magnitude >= limit
        ? std::copysign(std::pow(magnitude, 1./exponent), dp)
        : linearFlow * (dp/limit);
}

struct InvertedDrop {
    double pressure, derivative;
};
InvertedDrop inverseDrop(double v, double exponent, double limit, double linearFlow) {
    const double magnitude = std::abs(v);
    if (magnitude < linearFlow) return {v * (limit/linearFlow), limit/linearFlow};
    return {std::copysign(std::pow(magnitude, exponent), v),
            exponent * std::pow(magnitude, exponent-1.)};
}

// The Newton rows borrow these vectors. Keep their storage stable until both
// the Newton and damped trials have finished.
struct PassiveRows {
    const MixedPassiveProblem& model;
    const std::size_t n, m;
    std::vector<double> p, v, linearFlow, scale;
    std::vector<std::vector<std::pair<std::size_t, double>>> incident;

    explicit PassiveRows(const MixedPassiveProblem& input)
        : model(input), n(input.pressures.size()), m(input.branches.size()),
          p(input.pressures), v(m), linearFlow(m), scale(m), incident(n) {}

    bool prepareBranches() {
        for (std::size_t e = 0; e < m; ++e) {
            const auto& b = model.branches[e];
            if (b.source >= n || b.target >= n || b.source == b.target ||
                !std::isfinite(b.sourceHead) || !std::isfinite(b.targetHead) ||
                !positive(b.coefficientPositive) || !positive(b.coefficientNegative) ||
                !positive(b.massRatioPositive) || !positive(b.massRatioNegative) ||
                !positive(b.inverseExponent))
                return false;
            // Balance rows have normalized volume-flow units. Scale branch rows
            // by the smaller directional conductance in the same units.
            const double positiveConductance = b.coefficientPositive*b.massRatioPositive;
            const double negativeConductance = b.coefficientNegative*b.massRatioNegative;
            if (!positive(positiveConductance) || !positive(negativeConductance)) return false;
            scale[e] = std::min(positiveConductance, negativeConductance);
            linearFlow[e] = std::pow(model.linearLimit, 1./b.inverseExponent);
            if (!positive(scale[e]) || !positive(linearFlow[e]) ||
                !positive(model.linearLimit/linearFlow[e])) return false;
            const double dp = (model.pressures[b.source]-b.sourceHead) - (model.pressures[b.target]-b.targetHead);
            v[e] = normalizedFlow(dp, b.inverseExponent, model.linearLimit, linearFlow[e]);
            if (!std::isfinite(v[e])) return false;

            incident[b.source].emplace_back(e, 1.);
            incident[b.target].emplace_back(e, -1.);
        }
        return true;
    }

    bool anchoredComponents() const {
        std::vector<bool> anchored(n, false);
        std::queue<std::size_t> walk;
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::isfinite(model.pressures[i]) || !std::isfinite(model.fixedBalance[i])) return false;
            if (model.fixed[i]) {
                anchored[i] = true;
                walk.push(i);
            }
        }
        while (!walk.empty()) {
            const auto i = walk.front();
            walk.pop();
            for (const auto& [edge, sign] : incident[i]) {
                const auto& branch = model.branches[edge];
                const auto j = sign > 0. ? branch.target : branch.source;
                if (anchored[j]) continue;
                anchored[j] = true;
                walk.push(j);
            }
        }
        // Do not invent a new gauge policy or solve pressure-free islands.
        for (std::size_t i = 0; i < n; ++i)
            if (!model.fixed[i] && !anchored[i]) return false;
        return !std::all_of(model.fixed.begin(), model.fixed.end(), [](bool f) { return f; });
    }

    PressureNewtonProblem assemble() {
        PressureNewtonProblem problem;
        for (std::size_t i = 0; i < n; ++i)
            problem.parameters.push_back({&p[i], 1, model.fixed[i]});
        for (std::size_t e = 0; e < m; ++e)
            problem.parameters.push_back({&v[e], 1, false});
        for (std::size_t i = 0; i < n; ++i) {
            if (model.fixed[i]) continue;
            PressureNewtonResidual row;
            row.size = 1;
            for (const auto& [e, sign] : incident[i]) row.parameters.push_back(&v[e]);
            row.evaluate = [this, i](double const* const* values, double* residual, double** jac) {
                residual[0] = model.fixedBalance[i];
                for (std::size_t k = 0; k < incident[i].size(); ++k) {
                    const auto [e, sign] = incident[i][k];
                    const auto& b = model.branches[e];
                    const double u = values[k][0];
                    const double conductance = u >= 0.
                        ? b.coefficientPositive*b.massRatioPositive
                        : b.coefficientNegative*b.massRatioNegative;
                    const double d = sign * conductance;
                    residual[0] += d*u;
                    if (jac && jac[k]) jac[k][0] = d;
                }
                return std::isfinite(residual[0]);
            };
            problem.residuals.push_back(std::move(row));
        }
        for (std::size_t e = 0; e < m; ++e) {
            const auto& b = model.branches[e];
            PressureNewtonResidual row;
            row.size = 1;
            row.parameters = {&p[b.source], &p[b.target], &v[e]};
            row.evaluate = [this, e](double const* const* values, double* residual, double** jac) {
                const auto& b = model.branches[e];
                const auto drop = inverseDrop(values[2][0], b.inverseExponent,
                                              model.linearLimit, linearFlow[e]);
                residual[0] = scale[e] * ((values[0][0]-b.sourceHead) -
                                        (values[1][0]-b.targetHead) - drop.pressure);
                if (jac) {
                    if (jac[0]) jac[0][0] = scale[e];
                    if (jac[1]) jac[1][0] = -scale[e];
                    if (jac[2]) jac[2][0] = -scale[e]*drop.derivative;
                }
                return std::isfinite(residual[0]) && std::isfinite(drop.derivative);
            };
            problem.residuals.push_back(std::move(row));
        }
        return problem;
    }
};
} // namespace

MixedPassiveResult solveMixedPassivePressure(const MixedPassiveProblem& model,
                                              double residualTol,
                                              std::size_t maxIterations) {
    MixedPassiveResult result;
    const std::size_t n = model.pressures.size(), m = model.branches.size();
    if (n == 0 || m == 0 || model.fixed.size() != n || model.fixedBalance.size() != n ||
        !positive(model.linearLimit) || !positive(residualTol) || maxIterations == 0)
        return result;

    PassiveRows rows(model);
    if (!rows.prepareBranches() || !rows.anchoredComponents()) return result;
    result.eligible = true;
    auto problem = rows.assemble();

    // This is the alternative backend trial, not an expansion of the
    // primary pressure-only Newton/LM iteration budget.
    maxIterations = std::min<std::size_t>(maxIterations, 100);
    PressureNewtonCache cache(problem);
    PressureNewtonOptions options;
    options.residualTol = residualTol;
    options.maxIterations = static_cast<int>(std::min<std::size_t>(30, maxIterations));
    options.retainFailedCandidate = true;
    result.solve = cache.solve(options);
    if (result.solve.usable && !result.solve.finished) {
        const auto before = std::min<std::size_t>(result.solve.iterations, maxIterations);
        options.maxIterations = static_cast<int>(maxIterations-before);
        options.damped = true;
        options.retainFailedCandidate = false;
        if (options.maxIterations > 0) {
            auto lm = cache.solve(options);
            lm.iterations += result.solve.iterations;
            result.solve = lm;
        }
    }
    if (result.solve.finished) result.pressures = std::move(rows.p);
    return result;
}
} // namespace ventilation
