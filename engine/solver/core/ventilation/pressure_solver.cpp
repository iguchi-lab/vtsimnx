#include "core/ventilation/pressure_solver_impl.h"
#include "core/ventilation/pressure_native_constraints.h"
#include "core/ventilation/pressure_solver_internal.h"
#include "network/ventilation_network.h"
#include "utils/utils.h"
#include "../archenv/include/archenv.h"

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

bool PressureSolver::Impl::initializeSolverSetup(PressureSolverSetup& setup) {
    const auto& graph = network_.getGraph();
    const size_t vCount = static_cast<size_t>(graph.vertexCount());
    setup.initializeUnknowns(graph);
    if (setup.nodeNames.empty()) {
        writeDomainLog(logFile_, "圧力", "[WARN] 圧力計算対象のノードがありません");
        return false;
    }

    setup.incidentEdgesByVertex.assign(vCount, {});
    for (auto e : graph.edges()) {
        Vertex sv = graph.source(e);
        Vertex tv = graph.target(e);
        setup.incidentEdgesByVertex[static_cast<size_t>(sv)].push_back(e);
        setup.incidentEdgesByVertex[static_cast<size_t>(tv)].push_back(e);
    }
    return true;
}

ventilation::PressureNewtonProblem PressureSolver::Impl::buildNativeProblem(
        const PressureSolverSetup& setup, const std::vector<std::vector<Edge>>& incident) {
    ventilation::native_pressure::ProblemBuilder builder;
    const auto& graph = network_.getGraph();
    for (auto v : setup.unknowns)
        builder.addFlowBalance({v}, true, graph, setup.vertexToParameterIndexVec,
                               incident, network_.densityCache(), setup.pressures);
    builder.addGaugeAnchors(graph, setup.vertexToParameterIndexVec,
                            setup.pressures, &incident, logFile_, 1.0);
    return builder.view();
}

bool PressureSolver::Impl::ensurePrimaryProblemCached() {
    if (primaryProblemReady_ && primarySetup_) {
        primarySetup_->refreshPressures(network_.getGraph());
        return true;
    }

    primaryNewton_.reset();
    primaryNative_ = {};
    primarySetup_ = std::make_unique<PressureSolverSetup>();
    if (!initializeSolverSetup(*primarySetup_)) {
        primaryProblemReady_ = false;
        primarySetup_.reset();
        return false;
    }

    primaryNative_=buildNativeProblem(*primarySetup_, primarySetup_->incidentEdgesByVertex);
    if (!primaryNative_.parameters.empty()) {
        primaryNewton_=std::make_unique<ventilation::PressureNewtonCache>(primaryNative_);
    }
    primaryProblemReady_ = true;
    return true;
}
