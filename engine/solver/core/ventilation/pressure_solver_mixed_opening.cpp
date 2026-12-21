#include "core/ventilation/pressure_fallback_lm.h"
#include "core/ventilation/pressure_ceres_call.h"
#include "core/ventilation/pressure_mixed_opening.h"
#include "core/ventilation/flow_calculation.h"
#include "core/ventilation/pressure_native_constraints.h"
#include "core/ventilation/pressure_newton_ceres.h"
#include "core/ventilation/pressure_solver_trial_spec.h"
#include "network/ventilation_network.h"
#include "utils/utils.h"

#include <boost/range/iterator_range.hpp>
#include <cmath>
#include <utility>
#include <vector>

PressureMixedOpeningSolver::PressureMixedOpeningSolver(VentilationNetwork& network, std::ostream& logFile)
    : network_(network), logFile_(logFile), flowEval_(network, logFile) {}

std::optional<PressureSolveResult> PressureMixedOpeningSolver::tryMixedOpeningPressure(
        const SimulationConstants& constants, const PressureSolverSetup& setup,
        const VertexPressures& seed, double tolerance) {
    const auto& graph = network_.getGraph();
    const auto& indices = setup.vertexToParameterIndexVec;
    std::vector<Edge> openings;
    std::vector<double> flows;
    for (auto edge : boost::make_iterator_range(boost::edges(graph))) {
        const Vertex source = boost::source(edge, graph);
        const Vertex target = boost::target(edge, graph);
        const auto& properties = graph[edge];
        if (source == target || (indices[source] < 0 && indices[target] < 0) ||
            FlowCalculation::resolveFlowLaw(properties) != FlowCalculation::FlowLaw::SimpleOpening) {
            continue;
        }
        const double coefficient = ventilation::flow_curve::openingCoefficient(properties);
        if (!std::isfinite(coefficient) || coefficient <= 0.0) continue;
        openings.push_back(edge);
        flows.push_back(flowEval_.calculateFlowForEdge(seed, edge).value_or(0.0));
    }
    if (openings.empty()) return std::nullopt;

    std::vector<double> pressures(setup.nodeNames.size());
    for (const auto& [vertex, index] : setup.vertexToParameterIndex) {
        const double candidate = seed.at(vertex);
        pressures[index] = std::isfinite(candidate) ? candidate : setup.pressures[index];
    }
    ventilation::native_pressure::ProblemBuilder builder;
    const auto* density = network_.densityCache();
    for (const auto& [vertex, index] : setup.vertexToParameterIndex) {
        (void)index;
        builder.addFlowBalance({vertex}, true, graph, indices, setup.incidentEdgesByVertex, density,
            pressures, &openings, &flows);
    }
    auto pressureAt = [&](Vertex vertex) -> double* {
        const int index = indices[vertex];
        return index >= 0 ? &pressures[index] : nullptr;
    };
    for (size_t i = 0; i < openings.size(); ++i) {
        const Edge edge = openings[i];
        builder.addOpeningPressure(graph, edge, pressureAt(boost::source(edge, graph)),
            pressureAt(boost::target(edge, graph)), flows[i]);
    }
    builder.addGaugeAnchors(graph, indices, pressures, &setup.incidentEdgesByVertex, logFile_, 1.0);

    const double massBalanceRelative = effectiveVentilationBalanceRelativeTolerance(constants);
    auto evaluate = [&] {
        return flowEval_.evaluatePressureSolution(
            flowEval_.extractVertexPressures(pressures, indices),
            tolerance, /*keepBranchFlows=*/true, massBalanceRelative);
    };
    ventilation::PressureSearchSummary native;
    int steps = 0;
    if (ventilation::tryFallbackLm(builder.view(), tolerance, constants.maxInnerIterations,
                                   native, [&] { return evaluate().accepted; })) {
        steps = native.num_successful_steps;
    } else {
        auto problem = ventilation::pressureCeresProblem(builder.view());
        ceres::Solver::Options options;
        ventilation::configureStandardLmQr(options, constants);
        // The inverse pressure residual may have to resolve sub-nanopascal differences.
        options.function_tolerance = 1e-14;
        options.gradient_tolerance = 1e-14;
        options.parameter_tolerance = 1e-15;
        ceres::Solver::Summary summary;
        ventilation::solveWithCeres(options, problem.get(), &summary);
        steps = summary.num_successful_steps;
    }
    // Recompute from original laws. Auxiliary flows are search variables only.
    auto evaluation = evaluate();
    writeDomainLog(logFile_, "圧力", evaluation.accepted
        ? "開口枝の風量を未知数とした再試行: 物理収支合格"
        : "開口枝の風量を未知数とした再試行: 解を不採用");
    if (!evaluation.accepted) return std::nullopt;
    network_.setLastPressureConverged(true);
    return makeEvaluatedPressureResult(flowEval_.extractPressures(pressures, setup.nodeNames),
                                      std::move(evaluation),
                                      "mixed_opening", steps, /*usedFallback=*/true);
}
