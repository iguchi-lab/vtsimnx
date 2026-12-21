#include "core/ventilation/pressure_newton_ceres.h"
#include "core/ventilation/pressure_solver_impl.h"
#include "core/ventilation/pressure_native_constraints.h"
#include "core/ventilation/pressure_constraints.h"
#include "core/ventilation/pressure_solver_internal.h"
#include "network/ventilation_network.h"
#include "utils/utils.h"
#include "../archenv/include/archenv.h"

#include <boost/range/iterator_range.hpp>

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

bool PressureSolver::Impl::initializeSolverSetup(PressureSolverSetup& setup) {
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

void PressureSolver::Impl::addFlowBalanceConstraints(const PressureSolverSetup& setup, ceres::Problem& problem) {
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
    PressureConstraints::addPressureGaugeAnchors(
        problem,
        network_.getGraph(),
        setup.vertexToParameterIndexVec,
        setup.pressures,
        &setup.incidentEdgesByVertex,
        logFile_,
        /*anchorWeight=*/1.0);
}

ventilation::PressureNewtonProblem PressureSolver::Impl::buildPrimaryNativeProblem(const PressureSolverSetup& setup) {
    ventilation::native_pressure::ProblemBuilder builder;
    const auto* density=network_.densityCache();
    const auto& keyToVertex=network_.getKeyToVertex();
    for (const auto& nodeName:setup.nodeNames) {
        auto it=keyToVertex.find(nodeName);
        if (it==keyToVertex.end()) continue;
        builder.addFlowBalance({it->second},true,network_.getGraph(),
            setup.vertexToParameterIndexVec,setup.incidentEdgesByVertex,density,setup.pressures);
    }
    builder.addGaugeAnchors(network_.getGraph(),setup.vertexToParameterIndexVec,
                            setup.pressures,&setup.incidentEdgesByVertex,logFile_,1.0);
    return builder.view();
}

ceres::Problem& PressureSolver::Impl::getPrimaryCeresProblem() {
    if (!primaryProblem_) primaryProblem_=ventilation::pressureCeresProblem(primaryNative_);
    return *primaryProblem_;
}

bool PressureSolver::Impl::ensurePrimaryProblemCached() {
    if (primaryProblemReady_ && primarySetup_) {
        setInitialPressures(primarySetup_->pressures, primarySetup_->nodeNames);
        return true;
    }

    primaryNewton_.reset();
    primaryProblem_.reset();
    primaryNative_ = {};
    primarySetup_ = std::make_unique<PressureSolverSetup>();
    if (!initializeSolverSetup(*primarySetup_)) {
        primaryProblemReady_ = false;
        primarySetup_.reset();
        return false;
    }

    primaryNative_=buildPrimaryNativeProblem(*primarySetup_);
    if (!primaryNative_.parameters.empty()) {
        primaryNewton_=std::make_unique<ventilation::PressureNewtonCache>(primaryNative_);
    }
    primaryProblemReady_ = true;
    return true;
}
