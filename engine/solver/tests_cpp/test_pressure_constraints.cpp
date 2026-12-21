#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>


#include "core/ventilation/flow_calculation.h"
#include "core/ventilation/flow_jacobian.h"
#include "core/ventilation/pressure_native_constraints.h"
#include "core/ventilation/pressure_fallback_lm.h"

#include "../archenv/include/archenv.h"

// constraints 単体テストでは最小リンクにするため、ここで提供する。
double calculateDensity(double temperature) {
    return archenv::STANDARD_ATMOSPHERIC_PRESSURE /
           (archenv::GAS_CONSTANT_DRY_AIR * (temperature + 273.15));
}

namespace {

int g_failures = 0;

void fail(const std::string& msg) {
    ++g_failures;
    std::cerr << "[FAIL] " << msg << "\n";
}

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) fail(msg);
}

void expectNear(double actual, double expected, double tol, const std::string& msg) {
    const double diff = std::abs(actual - expected);
    if (!(diff <= tol)) {
        fail(msg + " (actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected) +
             ", diff=" + std::to_string(diff) + ", tol=" + std::to_string(tol) + ")");
    }
}

struct TwoNodeOneEdgeFixture {
    Graph g;
    Vertex vA{};
    Vertex vB{};
    Edge eAB{};
    bool okEdge = false;

    std::unordered_map<std::string, Vertex> nodeKeyToVertex;
    std::vector<int> vertexToParameterIndexVec;
    std::vector<std::vector<Edge>> incidentEdgesByVertex;
    std::ostringstream log;

    TwoNodeOneEdgeFixture() {
        vA = boost::add_vertex(g);
        vB = boost::add_vertex(g);

        g[vA].key = "A";
        g[vB].key = "B";
        g[vA].current_p = 0.0;
        g[vB].current_p = 0.0;
        g[vA].current_t = 20.0;
        g[vB].current_t = 20.0;

        EdgeProperties ep{};
        ep.type = "simple_opening";
        ep.alpha = 0.6;
        ep.area = 1.2;
        ep.h_from = 0.0;
        ep.h_to = 0.0;

        boost::tie(eAB, okEdge) = boost::add_edge(vA, vB, ep, g);
        expectTrue(okEdge, "fixture: add_edge succeeded");

        nodeKeyToVertex.emplace("A", vA);
        nodeKeyToVertex.emplace("B", vB);

        const size_t nV = boost::num_vertices(g);
        vertexToParameterIndexVec.assign(nV, -1);
        vertexToParameterIndexVec[static_cast<size_t>(vA)] = 0;
        vertexToParameterIndexVec[static_cast<size_t>(vB)] = 1;

        incidentEdgesByVertex.assign(nV, {});
        incidentEdgesByVertex[static_cast<size_t>(vA)].push_back(eAB);
        incidentEdgesByVertex[static_cast<size_t>(vB)].push_back(eAB);
    }
};

void testOpeningFlowInverse() {
    using namespace ventilation::flow_curve;
    const double coefficient = 1.7;
    const double limit = PressureHead::linearLimit;
    for (double dp : {-1e-5, -limit, -0.5 * limit, 0.0, 0.5 * limit, limit, 1e-5}) {
        const double q = squareRootFlow(PressureHead(dp), coefficient);
        const auto inverse = invertOpeningFlow(q, coefficient);
        expectNear(inverse.pressure, dp, 1e-19, "opening inverse preserves both pieces of the flow law");
        expectTrue(inverse.derivative > 0.0, "opening inverse is increasing, including at zero");
    }
}

void testMixedOpeningWithDuct() {
    for (double openingFlow : {-4.68 / 3600.0, 0.0, 4.68 / 3600.0}) {
        TwoNodeOneEdgeFixture fx;
        fx.g[fx.eAB].area = 2.0;
        fx.g[fx.eAB].alpha = 0.65;
        fx.g[fx.eAB].current_enabled = true;
        const Vertex outdoors = boost::add_vertex(fx.g);
        fx.g[outdoors].current_p = -35.8;
        fx.g[outdoors].current_t = 20.0;
        fx.vertexToParameterIndexVec.push_back(-1);
        fx.incidentEdgesByVertex.resize(3);
        auto addEdge = [&](Vertex source, Vertex target, EdgeProperties properties) {
            properties.current_enabled = true;
            const auto [edge, added] = boost::add_edge(source, target, properties, fx.g);
            expectTrue(added, "mixed fixture edge");
            fx.incidentEdgesByVertex[source].push_back(edge);
            fx.incidentEdgesByVertex[target].push_back(edge);
        };
        EdgeProperties duct{};
        duct.type = "pressure_loss";
        duct.current_enabled = true;
        duct.area = 0.0014;
        duct.k_total = 1.0;
        addEdge(fx.vB, outdoors, duct);
        const double expectedDuctFlow = FlowCalculation::calculateUnifiedFlow(37.0, duct);
        EdgeProperties supply{};
        supply.type = "fixed_flow";
        supply.current_vol = openingFlow;
        addEdge(outdoors, fx.vA, supply);
        supply.current_vol = expectedDuctFlow - openingFlow;
        addEdge(outdoors, fx.vB, supply);

        std::vector<double> pressures{1.2, 1.2};
        std::vector<Edge> mixed{fx.eAB};
        std::vector<double> flows{-openingFlow}; // Seed from the opposite direction.
        ventilation::native_pressure::ProblemBuilder native;
        for (Vertex node : {fx.vA, fx.vB})
            native.addFlowBalance({node}, true, fx.g, fx.vertexToParameterIndexVec,
                fx.incidentEdgesByVertex, nullptr, pressures, &mixed, &flows);
        native.addOpeningPressure(fx.g, fx.eAB, &pressures[0], &pressures[1], flows[0]);
        ventilation::PressureSearchSummary summary;
        const auto p0 = pressures, q0 = flows;
        bool checked = false;
        const bool rejected = ventilation::tryFallbackLm(native.view(), 1e-6, 100, summary, [&] {
            checked = true;
            return false;
        });
        expectTrue(summary.termination_type == ventilation::PressureTermination::NoConvergence &&
                   std::isfinite(summary.final_cost) &&
                   (openingFlow == 0.0 ? summary.final_cost == 0.0 : summary.final_cost > 0.0),
                   "rejected mixed LM reports restored seed cost");
        expectTrue(checked && !rejected && pressures == p0 && flows == q0,
                   "rejected mixed LM restores every pressure and auxiliary flow");
        expectTrue(ventilation::tryFallbackLm(native.view(), 1e-6, 100, summary, [&] {
            return std::abs(FlowCalculation::calculateUnifiedFlow(
                pressures[0]-pressures[1], fx.g[fx.eAB]) - openingFlow) < 5e-7;
        }), "native mixed opening meets strict internal target and forward check");
        expectNear(flows[0], openingFlow, 1e-10, "native mixed opening auxiliary flow");
        expectNear(FlowCalculation::calculateUnifiedFlow(pressures[0]-pressures[1],fx.g[fx.eAB]),
                   openingFlow, 5e-7, "native mixed original opening law");
        expectNear(FlowCalculation::calculateUnifiedFlow(pressures[1]-fx.g[outdoors].current_p,duct),
                   expectedDuctFlow, 5e-7, "native mixed original duct law");
        expectTrue(fx.g[fx.eAB].type == "simple_opening", "mixed solve keeps opening type");
    }
}

using ventilation::native_pressure::FlowBalanceCore;

double evalResidual(const FlowBalanceCore& row, const std::vector<double>& p) {
    const double* params[] = {&p[0], &p[1]};
    double residual = 0.;
    expectTrue(row.evaluate(params, &residual, nullptr), "flow residual evaluates");
    return residual;
}

std::vector<double> evalJacobian(const FlowBalanceCore& row, const std::vector<double>& p) {
    const double* params[] = {&p[0], &p[1]};
    std::vector<double> jac(2);
    double* columns[] = {&jac[0], &jac[1]};
    double residual = 0.;
    expectTrue(row.evaluate(params, &residual, columns), "flow Jacobian evaluates");
    return jac;
}

} // namespace

int main() {
    // -----------------------------
    // FlowBalanceConstraint: residual sign and analytic Jacobian
    // -----------------------------
    {
        TwoNodeOneEdgeFixture fx;
        FlowBalanceCore cA({fx.vA}, true, fx.g, fx.vertexToParameterIndexVec,
                           fx.incidentEdgesByVertex, nullptr, 2);
        FlowBalanceCore cB({fx.vB}, true, fx.g, fx.vertexToParameterIndexVec,
                           fx.incidentEdgesByVertex, nullptr, 2);
        std::vector<double> p = {10.0, 0.0}; // dp = pA - pB > 0 => flow A->B
        const double dp = p[0] - p[1];
        const double q = FlowCalculation::calculateUnifiedFlow(dp, fx.g[fx.eAB]);
        const double dQdp = FlowJacobianCommon::calculateJacobian(dp, fx.g[fx.eAB]);

        expectNear(evalResidual(cA, p), -q, 1e-12, "flow_balance(A): residual == -Q");
        expectNear(evalResidual(cB, p), +q, 1e-12, "flow_balance(B): residual == +Q");

        const auto JA = evalJacobian(cA, p);
        const auto JB = evalJacobian(cB, p);
        expectNear(JA[0], -dQdp, 1e-9, "flow_balance(A): dR/dpA");
        expectNear(JA[1], +dQdp, 1e-9, "flow_balance(A): dR/dpB");
        expectNear(JB[0], +dQdp, 1e-9, "flow_balance(B): dR/dpA");
        expectNear(JB[1], -dQdp, 1e-9, "flow_balance(B): dR/dpB");

        // numerical derivative check
        const double h = 1e-6;
        for (int i = 0; i < 2; ++i) {
            std::vector<double> p_plus = p;
            std::vector<double> p_minus = p;
            p_plus[static_cast<size_t>(i)] += h;
            p_minus[static_cast<size_t>(i)] -= h;
            const double dnumA = (evalResidual(cA, p_plus) - evalResidual(cA, p_minus)) / (2.0 * h);
            const double dnumB = (evalResidual(cB, p_plus) - evalResidual(cB, p_minus)) / (2.0 * h);
            expectNear(JA[static_cast<size_t>(i)], dnumA, 1e-6, "flow_balance(A): numeric jacobian match");
            expectNear(JB[static_cast<size_t>(i)], dnumB, 1e-6, "flow_balance(B): numeric jacobian match");
        }
    }

    // -----------------------------
    // FlowBalanceConstraint: missing node should be zero residual/jacobian
    // -----------------------------
    {
        TwoNodeOneEdgeFixture fx;
        FlowBalanceCore cMissing({}, true, fx.g, fx.vertexToParameterIndexVec,
                                 fx.incidentEdgesByVertex, nullptr, 2);
        std::vector<double> p = {10.0, 0.0};
        const double r = evalResidual(cMissing, p);
        expectNear(r, 0.0, 0.0, "flow_balance(missing): residual == 0");
        const auto J = evalJacobian(cMissing, p);
        expectNear(J[0], 0.0, 0.0, "flow_balance(missing): dR/dp0 == 0");
        expectNear(J[1], 0.0, 0.0, "flow_balance(missing): dR/dp1 == 0");
    }

    // -----------------------------
    // GroupFlowBalanceConstraint: group={A} should match flow_balance(A)
    // -----------------------------
    {
        TwoNodeOneEdgeFixture fx;
        std::vector<Vertex> group = {fx.vA};
        FlowBalanceCore cGroup(group, false, fx.g, fx.vertexToParameterIndexVec,
                               fx.incidentEdgesByVertex, nullptr, 2);

        std::vector<double> p = {10.0, 0.0};
        const double dp = p[0] - p[1];
        const double q = FlowCalculation::calculateUnifiedFlow(dp, fx.g[fx.eAB]);
        const double dQdp = FlowJacobianCommon::calculateJacobian(dp, fx.g[fx.eAB]);

        expectNear(evalResidual(cGroup, p), -q, 1e-12, "group_flow_balance({A}): residual == -Q");
        const auto J = evalJacobian(cGroup, p);
        expectNear(J[0], -dQdp, 1e-9, "group_flow_balance({A}): dR/dpA");
        expectNear(J[1], +dQdp, 1e-9, "group_flow_balance({A}): dR/dpB");
    }

    // -----------------------------
    // SoftAnchorConstraint: residual and jacobian
    // -----------------------------
    {
        double values[] = {10., 0.};
        const double* params[] = {values};
        double residual = 0., derivatives[] = {1., 1.};
        double* jac[] = {derivatives};
        expectTrue(ventilation::native_pressure::evaluateSoftAnchor(
            0, 123., .5, 2, params, &residual, jac), "anchor evaluates");
        expectNear(residual, .5 * (10. - 123.), 1e-12, "anchor residual");
        expectNear(derivatives[0], .5, 0., "anchor slope");
        expectNear(derivatives[1], 0., 0., "unrelated column");
    }

    {
        double pressure = 4.0;
        ventilation::native_pressure::ProblemBuilder builder;
        builder.addSoftAnchor(pressure, 3.0, 1e-9);
        pressure = -2.0;
        const auto& row = builder.view().residuals.at(0);
        const double* parameters[] = {row.parameters.at(0)};
        double residual = 0.0, derivative = 0.0;
        double* jacobians[] = {&derivative};
        expectTrue(row.evaluate(parameters, &residual, jacobians), "aggregate anchor evaluation");
        expectNear(residual, -5e-9, 1e-22, "aggregate anchor retains previous mean");
        expectNear(derivative, 1e-9, 0.0, "aggregate anchor weak weight");
    }

    testOpeningFlowInverse();
    testMixedOpeningWithDuct();

    if (g_failures == 0) {
        std::cout << "[OK] all tests passed\n";
        return 0;
    }
    std::cerr << "[NG] failures=" << g_failures << "\n";
    return 1;
}


