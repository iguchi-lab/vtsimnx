#include "core/ventilation/pressure_solver_impl.h"
#include "core/ventilation/flow_calculation.h"
#include "core/ventilation/pressure_balance.h"
#include "core/ventilation/pressure_constraints.h"
#include "core/ventilation/pressure_solver_internal.h"
#include "core/ventilation/pressure_solver_trial_spec.h"
#include "network/ventilation_network.h"
#include "utils/utils.h"
#include "../archenv/include/archenv.h"
#include <cmath>
#include <algorithm>
#include <set>
#include <unordered_set>
#include <sstream>
#include <iomanip>
#include <ctime>
#include <limits>

double calculateDensity(double temperature) {
    return archenv::STANDARD_ATMOSPHERIC_PRESSURE / 
           (archenv::GAS_CONSTANT_DRY_AIR * (temperature + 273.15));
}

PressureSolver::Impl::Impl(VentilationNetwork& network, std::ostream& logFile)
    : network_(network), logFile_(logFile) {}

PressureSolver::PressureSolver(VentilationNetwork& network, std::ostream& logFile)
    : impl_(std::make_unique<Impl>(network, logFile)) {}

PressureSolver::~PressureSolver() = default;

PressureSolver::PressureSolver(PressureSolver&&) noexcept = default;
PressureSolver& PressureSolver::operator=(PressureSolver&&) noexcept = default;

PressureSolveResult PressureSolver::solveDetailed(const SimulationConstants& constants, bool refineForCoupling) {
    return impl_->solvePressures(constants, refineForCoupling);
}

PressureSolver::SolverResult PressureSolver::solvePressures(const SimulationConstants& constants) {
    return solveDetailed(constants).asTuple();
}

double PressureSolver::Impl::calculateTotalPressure(double pressure, double temperature, double height) const {
    double rho = calculateDensity(temperature);
    return pressure - rho * archenv::GRAVITY * height;
}

std::optional<double> PressureSolver::Impl::calculatePressureDifference(
    const VertexProperties& sourceNode,
    const VertexProperties& targetNode,
    const EdgeProperties& edgeData,
    const PressureMap& pressureMap) const {
    
    auto sourcePressureIt = pressureMap.find(sourceNode.key);
    auto targetPressureIt = pressureMap.find(targetNode.key);
    
    if (sourcePressureIt == pressureMap.end() || targetPressureIt == pressureMap.end()) {
        return std::nullopt;
    }
    
    double source_total = calculateTotalPressure(
        sourcePressureIt->second, sourceNode.current_t, edgeData.h_from);
    double target_total = calculateTotalPressure(
        targetPressureIt->second, targetNode.current_t, edgeData.h_to);
    
    return source_total - target_total;
}

void PressureSolver::Impl::setInitialPressures(std::vector<double>& pressures, 
                                        const std::vector<std::string>& nodeNames) {
    if (pressures.size() != nodeNames.size()) {
        writeDomainLog(logFile_, "圧力",
                       "[WARN] 圧力配列とノード名配列のサイズが一致しません (" +
                           std::to_string(pressures.size()) + " vs " +
                           std::to_string(nodeNames.size()) + ")");
        return;
    }
    
    const auto& graph = network_.getGraph();
    const auto& keyToVertex = network_.getKeyToVertex();
    for (size_t i = 0; i < pressures.size(); ++i) {
        auto it = keyToVertex.find(nodeNames[i]);
        if (it != keyToVertex.end()) {
            pressures[i] = graph[it->second].current_p;
        } else {
            pressures[i] = 0.0;
        }
    }
}

bool PressureSolver::Impl::initializeSolverSetup(SolverSetup& setup) {
    const auto& graph = network_.getGraph();
    const size_t vCount = static_cast<size_t>(boost::num_vertices(graph));
    setup.vertexToParameterIndexVec.assign(vCount, -1);

    auto vertex_range = boost::vertices(graph);
    size_t parameterIndex = 0;
    for (auto vertex : boost::make_iterator_range(vertex_range)) {
        const auto& nodeData = graph[vertex];
        if (nodeData.calc_p) {
            setup.nodeNames.push_back(nodeData.key);
            setup.vertexToParameterIndex[vertex] = parameterIndex++;
            setup.vertexToParameterIndexVec[static_cast<size_t>(vertex)] =
                static_cast<int>(parameterIndex - 1);
        }
    }

    if (setup.nodeNames.empty()) {
        writeDomainLog(logFile_, "圧力", "[WARN] 圧力計算対象のノードがありません");
        return false;
    }

    setup.pressures.resize(setup.nodeNames.size());
    setInitialPressures(setup.pressures, setup.nodeNames);

    setup.incidentEdgesByVertex.assign(vCount, {});
    for (auto e : boost::make_iterator_range(boost::edges(graph))) {
        Vertex sv = boost::source(e, graph);
        Vertex tv = boost::target(e, graph);
        setup.incidentEdgesByVertex[static_cast<size_t>(sv)].push_back(e);
        setup.incidentEdgesByVertex[static_cast<size_t>(tv)].push_back(e);
    }
    return true;
}

void PressureSolver::Impl::addFlowBalanceConstraints(const SolverSetup& setup, ceres::Problem& problem) {
    const auto* density = network_.densityCache();
    const auto& keyToVertex = network_.getKeyToVertex();
    for (const std::string& nodeName : setup.nodeNames) {
        auto it = keyToVertex.find(nodeName);
        if (it == keyToVertex.end()) {
            continue;
        }
        PressureConstraints::addFlowBalanceConstraint(problem, it->second,
            network_.getGraph(), setup.vertexToParameterIndexVec,
            setup.incidentEdgesByVertex, density, setup.pressures);
    }
    addPressureGaugeAnchors(setup, problem);
}

void PressureSolver::Impl::addPressureGaugeAnchors(const SolverSetup& setup, ceres::Problem& problem) {
    addPressureGaugeAnchors(network_.getGraph(),
                            setup.vertexToParameterIndexVec,
                            setup.pressures,
                            &setup.incidentEdgesByVertex,
                            problem,
                            /*anchorWeight=*/1.0);
}

void PressureSolver::Impl::addPressureGaugeAnchors(
        const Graph& graph,
        const std::vector<int>& vertexToParameterIndexVec,
        const std::vector<double>& pressures,
        const std::vector<std::vector<Edge>>* incidentEdgesByVertex,
        ceres::Problem& problem,
        double anchorWeight) {
    PressureConstraints::addPressureGaugeAnchors(
        problem,
        graph,
        vertexToParameterIndexVec,
        pressures,
        incidentEdgesByVertex,
        logFile_,
        anchorWeight);
}

PressureMap PressureSolver::Impl::extractPressures(const std::vector<double>& pressures,
                                            const std::vector<std::string>& nodeNames) {
    PressureMap pressureMap;
    for (size_t i = 0; i < nodeNames.size(); ++i) {
        pressureMap[nodeNames[i]] = pressures[i];
    }
    
    const auto& graph = network_.getGraph();
    auto vertex_range = boost::vertices(graph);
    for (auto vertex : boost::make_iterator_range(vertex_range)) {
        const auto& properties = graph[vertex];
        if (!properties.calc_p) {
            pressureMap[properties.key] = properties.current_p;
        }
    }
    return pressureMap;
}

FlowBalanceMap PressureSolver::Impl::verifyBalance(const FlowRateMap& flowRates) {
    FlowBalanceMap balance;

    const auto& graph = network_.getGraph();

    auto vertex_range = boost::vertices(graph);
    for (auto vertex : boost::make_iterator_range(vertex_range)) {
        balance[graph[vertex].key] = 0.0;
    }

    for (const auto& kv : flowRates) {
        const auto& edgeKey = kv.first;
        const std::string& srcName = edgeKey.first;
        const std::string& dstName = edgeKey.second;
        double q = kv.second;

        if (q == 0.0) continue;

        balance[srcName] -= q;
        balance[dstName] += q;
    }

    return balance;
}

std::optional<double> PressureSolver::Impl::calculateFlowForEdge(const PressureMap& pressureMap, Edge edge) const {
    const auto& graph = network_.getGraph();
    auto sv = boost::source(edge, graph);
    auto tv = boost::target(edge, graph);
    const auto& sourceNode = graph[sv];
    const auto& targetNode = graph[tv];
    const auto& edgeData = graph[edge];

    auto dpOpt = calculatePressureDifference(sourceNode, targetNode, edgeData, pressureMap);
    if (!dpOpt) {
        return std::nullopt;
    }
    const double dp = *dpOpt;
    if (!std::isfinite(dp)) {
        return std::nullopt;
    }
    double flow = FlowCalculation::calculateUnifiedFlow(dp, edgeData);
    if (!std::isfinite(flow)) {
        return std::nullopt;
    }
    return flow;
}

PressureSolver::Impl::FlowComputationResult PressureSolver::Impl::calculateFlowRates(
        const PressureMap& pressureMap, bool keepBranchFlows) {
    FlowComputationResult result;
    
    const auto& graph = network_.getGraph();
    if (keepBranchFlows) result.branchFlows.reserve(boost::num_edges(graph));
    auto edge_range = boost::edges(graph);
    
    for (auto edge : boost::make_iterator_range(edge_range)) {
        auto sourceVertex = boost::source(edge, graph);
        auto targetVertex = boost::target(edge, graph);
        
        const auto& sourceNode = graph[sourceVertex];
        const auto& targetNode = graph[targetVertex];
        
        auto flowOpt = calculateFlowForEdge(pressureMap, edge);
        if (!flowOpt) {
            result.ok = false;
            result.detail = "missing_or_nonfinite_flow:" + sourceNode.key + "->" + targetNode.key;
            writeDomainLog(logFile_, "圧力", "[ERROR] 風量評価失敗（圧力欠落または非有限） - " +
                     sourceNode.key + " → " + targetNode.key);
            result.flows.clear();
            return result;
        }
        
        std::pair<std::string, std::string> edgeKey = {sourceNode.key, targetNode.key};
        result.flows[edgeKey] += *flowOpt;
        if (keepBranchFlows && !result.branchFlows.emplace(graph[edge].unique_id, *flowOpt).second) {
            result.ok = false;
            result.detail = "duplicate_branch_id:" + graph[edge].unique_id;
            writeDomainLog(logFile_, "圧力", "[ERROR] 換気枝IDの重複: " + graph[edge].unique_id);
            return result;
        }
    }
    
    return result;
}

ventilation::PressureSolutionEvaluation PressureSolver::Impl::evaluatePressureSolution(
        const PressureMap& pressureMap,
        double massBalanceMaxAbs,
        bool keepBranchFlows) {
    ventilation::PressureSolutionEvaluation eval;
    FlowComputationResult flowComp = calculateFlowRates(pressureMap, keepBranchFlows);
    if (!flowComp.ok) {
        eval.flowOk = false;
        eval.accepted = false;
        eval.detail = flowComp.detail;
        return eval;
    }
    eval.flowOk = true;
    eval.flows = std::move(flowComp.flows);
    eval.branchFlows = std::move(flowComp.branchFlows);
    eval.allNodeBalances = verifyBalance(eval.flows);
    eval.solvedNodeMetrics = ventilation::computePressureUnknownBalanceMetrics(
        eval.allNodeBalances, network_.getGraph());
    eval.accepted = ventilation::acceptMassBalance(eval.solvedNodeMetrics, massBalanceMaxAbs);
    return eval;
}

std::optional<PressureSolveResult> PressureSolver::Impl::tryMixedOpeningPressure(
        const SimulationConstants& constants, const SolverSetup& setup,
        const PressureMap& seed, double tolerance) {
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
        flows.push_back(calculateFlowForEdge(seed, edge).value_or(0.0));
    }
    if (openings.empty()) return std::nullopt;

    std::vector<double> pressures(setup.nodeNames.size());
    for (size_t i = 0; i < pressures.size(); ++i) {
        const double candidate = seed.at(setup.nodeNames[i]);
        pressures[i] = std::isfinite(candidate) ? candidate : setup.pressures[i];
    }
    ceres::Problem problem;
    const auto* density = network_.densityCache();
    for (const auto& [vertex, index] : setup.vertexToParameterIndex) {
        (void)index;
        PressureConstraints::addMixedFlowBalanceConstraint(
            problem, vertex, graph, indices, setup.incidentEdgesByVertex, density,
            pressures, openings, flows);
    }
    auto pressureAt = [&](Vertex vertex) -> double* {
        const int index = indices[vertex];
        return index >= 0 ? &pressures[index] : nullptr;
    };
    for (size_t i = 0; i < openings.size(); ++i) {
        const Edge edge = openings[i];
        PressureConstraints::addOpeningPressureConstraint(
            problem, graph, edge, pressureAt(boost::source(edge, graph)),
            pressureAt(boost::target(edge, graph)), flows[i]);
    }
    addPressureGaugeAnchors(graph, indices, pressures, &setup.incidentEdgesByVertex, problem, 1.0);

    ceres::Solver::Options options;
    ventilation::configureStandardLmQr(options, constants);
    // The inverse pressure residual may have to resolve sub-nanopascal differences.
    options.function_tolerance = 1e-14;
    options.gradient_tolerance = 1e-14;
    options.parameter_tolerance = 1e-15;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    auto candidate = extractPressures(pressures, setup.nodeNames);
    // Recompute all flows from the original laws. Auxiliary flows are search variables only.
    auto evaluation = evaluatePressureSolution(candidate, tolerance, /*keepBranchFlows=*/true);
    writeDomainLog(logFile_, "圧力", evaluation.accepted
        ? "開口枝の風量を未知数とした再試行: 物理収支合格"
        : "開口枝の風量を未知数とした再試行: 解を不採用");
    if (!evaluation.accepted) return std::nullopt;
    network_.setLastPressureConverged(true);
    return makeEvaluatedPressureResult(std::move(candidate), std::move(evaluation),
                                      "mixed_opening", summary, /*usedFallback=*/true);
}

ventilation::InterfaceFlowConsistency PressureSolver::Impl::evaluateInterfaceFlowConsistency(
        const PressureMap& pressureMap,
        const std::vector<std::pair<Edge, double>>& frozenFlows) const {
    ventilation::InterfaceFlowConsistency out;
    out.ok = true;
    out.finite = true;
    for (const auto& item : frozenFlows) {
        const Edge e = item.first;
        const double qFixed = item.second;
        auto qOpt = calculateFlowForEdge(pressureMap, e);
        if (!qOpt || !std::isfinite(*qOpt) || !std::isfinite(qFixed)) {
            out.ok = false;
            out.finite = false;
            return out;
        }
        out.maxAbs = std::max(out.maxAbs, std::abs(*qOpt - qFixed));
        ++out.edgeCount;
    }
    return out;
}

std::optional<PressureSolver::Impl::SolverResult> PressureSolver::Impl::tryPrimaryWarmStart(
        const SimulationConstants& constants,
        SolverSetup& setup,
        const PressureMap& seedPressures,
        double massBalanceMaxAbs) {
    for (size_t i = 0; i < setup.nodeNames.size(); ++i) {
        auto it = seedPressures.find(setup.nodeNames[i]);
        if (it != seedPressures.end() && std::isfinite(it->second)) {
            setup.pressures[i] = it->second;
        }
    }

    // setup が primary キャッシュと同一なら Problem を再利用
    ceres::Problem* problemPtr = nullptr;
    std::unique_ptr<ceres::Problem> ephemeral;
    if (primaryProblemReady_ && primaryProblem_ && primarySetup_ && &setup == primarySetup_.get()) {
        problemPtr = primaryProblem_.get();
    } else {
        ephemeral = std::make_unique<ceres::Problem>();
        addFlowBalanceConstraints(setup, *ephemeral);
        problemPtr = ephemeral.get();
    }

    ceres::Solver::Summary summary;
    searchPrimaryPressure(constants, *problemPtr, summary, setup, massBalanceMaxAbs);

    PressureMap pressureMap = extractPressures(setup.pressures, setup.nodeNames);
    auto eval = evaluatePressureSolution(pressureMap, massBalanceMaxAbs, /*keepBranchFlows=*/true);
    {
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(6);
        oss << "[Fallback] warm-start 評価 | ceres_cost=" << summary.final_cost
            << " | mass_maxAbs=" << (eval.flowOk ? eval.solvedNodeMetrics.maxAbs : -1.0)
            << " | mass_tol=" << massBalanceMaxAbs
            << " | flow_ok=" << (eval.flowOk ? 1 : 0)
            << " | accepted=" << (eval.accepted ? 1 : 0);
        writeDomainLog(logFile_, "圧力", oss.str());
    }
    if (!eval.accepted) {
        return std::nullopt;
    }
    network_.setLastPressureConverged(true);
    return makeEvaluatedPressureResult(std::move(pressureMap), std::move(eval),
                                       "fallback_warmstart", summary, /*usedFallback=*/true);
}

std::optional<std::map<std::string, double>> PressureSolver::Impl::calculateIndividualFlowRates(
    const PressureMap& pressureMap) {
    std::map<std::string, double> individualFlowRates;
    
    const auto& graph = network_.getGraph();
    auto edge_range = boost::edges(graph);
    
    for (auto edge : boost::make_iterator_range(edge_range)) {
        const auto& edgeData = graph[edge];
        auto flowOpt = calculateFlowForEdge(pressureMap, edge);
        if (!flowOpt) {
            auto sourceVertex = boost::source(edge, graph);
            auto targetVertex = boost::target(edge, graph);
            writeDomainLog(logFile_, "圧力", "[ERROR] 個別風量評価失敗 - " + edgeData.unique_id +
                     " (" + graph[sourceVertex].key + " → " + graph[targetVertex].key + ")");
            return std::nullopt;
        }
        individualFlowRates[edgeData.unique_id] = *flowOpt;
    }
    
    return individualFlowRates;
}

bool PressureSolver::Impl::ensurePrimaryProblemCached() {
    if (primaryProblemReady_ && primaryProblem_ && primarySetup_) {
        setInitialPressures(primarySetup_->pressures, primarySetup_->nodeNames);
        return true;
    }

    primarySetup_ = std::make_unique<SolverSetup>();
    if (!initializeSolverSetup(*primarySetup_)) {
        primaryProblemReady_ = false;
        primaryProblem_.reset();
        primarySetup_.reset();
        return false;
    }

    primaryProblem_ = std::make_unique<ceres::Problem>();
    addFlowBalanceConstraints(*primarySetup_, *primaryProblem_);
    primaryProblemReady_ = true;
    return true;
}
