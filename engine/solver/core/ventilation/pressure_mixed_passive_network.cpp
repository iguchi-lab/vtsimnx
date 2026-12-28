#include "core/ventilation/pressure_mixed_passive_network.h"
#include "core/ventilation/air_density.h"
#include "core/ventilation/flow_calculation.h"
#include "core/ventilation/mass_flow.h"
#include "core/ventilation/pressure_flow_eval.h"
#include "network/ventilation_network.h"
#include "utils/utils.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <utility>

namespace ventilation {
// Unsupported branches reject the entire trial before any pressure is changed.
static bool buildPassiveModel(MixedPassiveProblem& model, const Graph& graph,
                              PressureFlowEval& flow, const PressureSolverSetup& setup) {
    const auto& indices = setup.vertexToParameterIndexVec;
    const auto n = graph.vertexCount();
    if (indices.size() != n) return false;
    model.pressures = flow.extractVertexPressures(setup.pressures, indices);
    model.fixed.resize(n);
    model.fixedBalance.assign(n, 0.);
    model.linearLimit = flow_curve::pressureLinearLimitPa();
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(model.pressures[i])) return false;
        model.fixed[i] = indices[i] < 0;
    }
    const bool mass = flow_curve::massBalance();
    using FlowCalculation::FlowLaw;
    for (auto edge : graph.edges()) {
        const auto s = graph.source(edge), t = graph.target(edge);
        if (s == t || (model.fixed[s] && model.fixed[t])) continue;
        const auto& e = graph[edge];
        const auto law = FlowCalculation::resolveFlowLaw(e);
        if (law == FlowLaw::Disabled) continue;
        if (law == FlowLaw::FixedVolume) {
            if (!std::isfinite(e.current_vol)) return false;
            model.fixedBalance[s] += e.current_vol;
            model.fixedBalance[t] -= e.current_vol;
            continue;
        }
        if (law != FlowLaw::Gap && law != FlowLaw::SimpleOpening &&
            law != FlowLaw::PressureLoss) return false;

        const auto& sn = graph[s];
        const auto& tn = graph[t];
        double kp = 0., km = 0., exponent = 2.;
        if (law == FlowLaw::Gap) {
            kp = km = e.a;
            exponent = e.n == 0. ? 1. : e.n;
        } else {
            const double rs = pressureDensity(sn.current_t, sn.current_x);
            const double rt = pressureDensity(tn.current_t, tn.current_x);
            const double rp = coefficientDensity(1., rs, rt);
            const double rm = coefficientDensity(-1., rs, rt);
            if (law == FlowLaw::SimpleOpening) {
                kp = flow_curve::openingCoefficient(e, rp);
                km = flow_curve::openingCoefficient(e, rm);
            } else {
                const auto cp = flow_curve::pressureLossCoefficient(e, rp);
                const auto cm = flow_curve::pressureLossCoefficient(e, rm);
                if (!cp || !cm) return false;
                kp = *cp;
                km = *cm;
            }
        }
        const double ds = dryDensity(sn.current_t, sn.current_x);
        const double dt = dryDensity(tn.current_t, tn.current_x);
        model.branches.push_back({
            s, t,
            -flow.calculateTotalPressure(0., sn.current_t, e.h_from, sn.current_x),
            -flow.calculateTotalPressure(0., tn.current_t, e.h_to, tn.current_x),
            kp, km,
            mass ? massFlowRatio(law, 1., ds, dt) : 1.,
            mass ? massFlowRatio(law, -1., ds, dt) : 1.,
            exponent});
    }
    return true;
}

NativeMixedPassiveTrial tryNativeMixedPassive(
    VentilationNetwork& network, PressureFlowEval& flow,
    const PressureSolverSetup& setup, const SimulationConstants& constants,
    double massBalanceMaxAbs, std::ostream& log) {
    NativeMixedPassiveTrial trial;
    MixedPassiveProblem model;
    if (!buildPassiveModel(model, network.getGraph(), flow, setup)) return trial;
    trial.result = solveMixedPassivePressure(
        model, std::min(1e-13, 0.1*massBalanceMaxAbs), constants.maxInnerIterations);
    if (!trial.result.eligible) return trial;

    const auto& solve = trial.result.solve;
    std::ostringstream message;
    message << std::scientific << std::setprecision(6)
            << "Native mixed P/Q: " << (solve.finished ? "strict mixed residual met" : solve.reason)
            << " | iter=" << solve.iterations << " | cost=" << solve.finalCost;
    writeDomainLog(log, "圧力", message.str());
    if (!solve.finished) return trial;

    const auto& indices = setup.vertexToParameterIndexVec;
    auto pressures = setup.pressures;
    for (std::size_t i = 0; i < indices.size(); ++i)
        if (indices[i] >= 0)
            pressures[static_cast<std::size_t>(indices[i])] = trial.result.pressures[i];
    auto vertexPressures = flow.extractVertexPressures(pressures, indices);
    auto eval = flow.evaluatePressureSolution(
        vertexPressures, massBalanceMaxAbs, true,
        effectiveVentilationBalanceRelativeTolerance(constants));
    const bool strict = eval.passesStrictBalance(0.1 * massBalanceMaxAbs);
    std::ostringstream audit;
    audit << std::scientific << std::setprecision(6)
          << "Native mixed P/Q forward audit: " << (strict ? "accepted" : "rejected")
          << " | mass_maxAbs=" << eval.solvedNodeMetrics.maxAbs
          << " | strict_limit=" << 0.1*massBalanceMaxAbs;
    writeDomainLog(log, "圧力", audit.str());
    if (strict) trial.candidate.emplace(NativeMixedPassiveCandidate{
        std::move(pressures), {std::move(vertexPressures), std::move(eval)}});
    return trial;
}
} // namespace ventilation
