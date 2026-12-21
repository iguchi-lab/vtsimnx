#include "core/ventilation/pressure_constraints.h"
#include "core/ventilation/pressure_native_constraints.h"

#include <ceres/ceres.h>

namespace {

// Retain the Ceres adapter on the existing production path. Both adapters
// evaluate the same residual core and branch-share implementation.
class FlowBalanceConstraintImpl final : public ceres::CostFunction,
                                       public ventilation::native_pressure::FlowBalanceCore {
public:
    FlowBalanceConstraintImpl(
        const std::vector<Vertex>& vertices, bool singleNode, const Graph& graph,
        const std::vector<int>& indices, const std::vector<std::vector<Edge>>& incident,
        const std::vector<double>* density, size_t numParameters,
        const std::vector<Edge>* openingEdges = nullptr)
        : FlowBalanceCore(vertices, singleNode, graph, indices, incident, density,
                          numParameters, openingEdges) {
        set_num_residuals(1);
        mutable_parameter_block_sizes()->assign(parameterIndices().size(), 1);
    }

    void addToProblem(ceres::Problem& problem, const std::vector<double>& pressures,
                      std::vector<double>* openingFlows = nullptr) {
        problem.AddResidualBlock(this, nullptr, blocks(pressures, openingFlows));
    }

    bool Evaluate(double const* const* parameters, double* residuals,
                  double** jacobians) const override {
        return evaluate(parameters, residuals, jacobians);
    }
};

class OpeningPressureConstraint final : public ceres::CostFunction,
                                        public ventilation::native_pressure::OpeningPressureCore {
public:
    OpeningPressureConstraint(const Graph& graph, Edge edge, bool sourceUnknown, bool targetUnknown)
        : OpeningPressureCore(graph, edge, sourceUnknown, targetUnknown) {
        set_num_residuals(1);
        mutable_parameter_block_sizes()->assign(1 + sourceUnknown + targetUnknown, 1);
    }

    bool Evaluate(double const* const* p, double* residual, double** jacobian) const override {
        return evaluate(p, residual, jacobian);
    }
};

// =============================================================================
// SoftAnchorConstraint - アンカー制約（解析ヤコビアン版）
// =============================================================================
class SoftAnchorConstraintImpl : public ceres::CostFunction {
public:
    SoftAnchorConstraintImpl(size_t parameterIndex, double targetPressure, double weight, size_t numParameters)
        : parameterIndex_(parameterIndex),
          targetPressure_(targetPressure),
          weight_(weight),
          numParameters_(numParameters) {
        set_num_residuals(1);
        mutable_parameter_block_sizes()->push_back(static_cast<int>(numParameters));
    }

    bool Evaluate(double const* const* parameters,
                  double* residuals,
                  double** jacobians) const override {
        return ventilation::native_pressure::evaluateSoftAnchor(
            parameterIndex_, targetPressure_, weight_, numParameters_, parameters, residuals, jacobians);
    }

private:
    size_t parameterIndex_;
    double targetPressure_;
    double weight_;
    size_t numParameters_;
};

// 存在しないノード名向け（残差・ヤコビアンともゼロ）
class ZeroResidualConstraintImpl : public ceres::CostFunction {
public:
    explicit ZeroResidualConstraintImpl(size_t numParameters)
        : numParameters_(numParameters) {
        set_num_residuals(1);
        mutable_parameter_block_sizes()->push_back(static_cast<int>(numParameters));
    }

    bool Evaluate(double const* const* /*parameters*/,
                  double* residuals,
                  double** jacobians) const override {
        residuals[0] = 0.0;
        if (jacobians && jacobians[0]) {
            std::fill(jacobians[0], jacobians[0] + static_cast<int>(numParameters_), 0.0);
        }
        return true;
    }

private:
    size_t numParameters_;
};

} // namespace

namespace PressureConstraints {

ceres::CostFunction* createFlowBalanceConstraint(
    Vertex nodeVertex,
    const Graph& graph,
    const std::vector<int>& vertexToParameterIndexVec,
    const std::vector<std::vector<Edge>>& incidentEdgesByVertex,
    const std::vector<double>* densityByVertex,
    size_t numParameters,
    std::ostream& logFile) {
    (void)logFile;
    return new FlowBalanceConstraintImpl({nodeVertex}, true, graph,
        vertexToParameterIndexVec, incidentEdgesByVertex, densityByVertex,
        numParameters);
}

ceres::CostFunction* createFlowBalanceConstraint(
    const std::string& nodeName,
    const Graph& graph,
    const std::unordered_map<std::string, Vertex>& nodeKeyToVertex,
    const std::vector<int>& vertexToParameterIndexVec,
    const std::vector<std::vector<Edge>>& incidentEdgesByVertex,
    size_t numParameters,
    std::ostream& logFile) {
    auto it = nodeKeyToVertex.find(nodeName);
    if (it == nodeKeyToVertex.end()) {
        return new ZeroResidualConstraintImpl(numParameters);
    }
    return createFlowBalanceConstraint(it->second,
                                       graph,
                                       vertexToParameterIndexVec,
                                       incidentEdgesByVertex,
                                       /*densityByVertex=*/nullptr,
                                       numParameters,
                                       logFile);
}

ceres::CostFunction* createGroupFlowBalanceConstraint(
    const std::vector<Vertex>& groupVertices,
    const Graph& graph,
    const std::vector<int>& vertexToParameterIndexVec,
    const std::vector<std::vector<Edge>>& incidentEdgesByVertex,
    const std::vector<double>* densityByVertex,
    size_t numParameters,
    std::ostream& logFile) {
    (void)logFile;
    return new FlowBalanceConstraintImpl(groupVertices, false, graph,
        vertexToParameterIndexVec, incidentEdgesByVertex, densityByVertex,
        numParameters);
}

ceres::CostFunction* createGroupFlowBalanceConstraint(
    const std::vector<Vertex>& groupVertices,
    const Graph& graph,
    const std::vector<int>& vertexToParameterIndexVec,
    const std::vector<std::vector<Edge>>& incidentEdgesByVertex,
    size_t numParameters,
    std::ostream& logFile) {
    return createGroupFlowBalanceConstraint(groupVertices,
                                            graph,
                                            vertexToParameterIndexVec,
                                            incidentEdgesByVertex,
                                            /*densityByVertex=*/nullptr,
                                            numParameters,
                                            logFile);
}

ceres::CostFunction* createSoftAnchorConstraint(
    size_t parameterIndex,
    double targetPressure,
    double weight,
    size_t numParameters) {
    return new SoftAnchorConstraintImpl(parameterIndex, targetPressure, weight, numParameters);
}

void addFlowBalanceConstraint(
    ceres::Problem& problem, Vertex nodeVertex, const Graph& graph,
    const std::vector<int>& vertexToParameterIndexVec,
    const std::vector<std::vector<Edge>>& incidentEdgesByVertex,
    const std::vector<double>* densityByVertex, const std::vector<double>& pressures) {
    auto* cost = new FlowBalanceConstraintImpl({nodeVertex}, true, graph,
        vertexToParameterIndexVec, incidentEdgesByVertex, densityByVertex, pressures.size());
    cost->addToProblem(problem, pressures);
}

void addGroupFlowBalanceConstraint(
    ceres::Problem& problem, const std::vector<Vertex>& groupVertices, const Graph& graph,
    const std::vector<int>& vertexToParameterIndexVec,
    const std::vector<std::vector<Edge>>& incidentEdgesByVertex,
    const std::vector<double>* densityByVertex, const std::vector<double>& pressures) {
    auto* cost = new FlowBalanceConstraintImpl(groupVertices, false, graph,
        vertexToParameterIndexVec, incidentEdgesByVertex, densityByVertex, pressures.size());
    cost->addToProblem(problem, pressures);
}

void addMixedFlowBalanceConstraint(
    ceres::Problem& problem, Vertex nodeVertex, const Graph& graph,
    const std::vector<int>& vertexToParameterIndexVec,
    const std::vector<std::vector<Edge>>& incidentEdgesByVertex,
    const std::vector<double>* densityByVertex, const std::vector<double>& pressures,
    const std::vector<Edge>& openingEdges, std::vector<double>& openingFlows) {
    auto* cost = new FlowBalanceConstraintImpl({nodeVertex}, true, graph,
        vertexToParameterIndexVec, incidentEdgesByVertex, densityByVertex, pressures.size(),
        &openingEdges);
    cost->addToProblem(problem, pressures, &openingFlows);
}

void addOpeningPressureConstraint(ceres::Problem& problem, const Graph& graph, Edge edge,
                                  double* sourcePressure, double* targetPressure, double& flow) {
    std::vector<double*> blocks{&flow};
    if (sourcePressure) blocks.push_back(sourcePressure);
    if (targetPressure) blocks.push_back(targetPressure);
    problem.AddResidualBlock(
        new OpeningPressureConstraint(graph, edge, sourcePressure != nullptr, targetPressure != nullptr),
        nullptr, blocks);
}

void addPressureGaugeAnchors(
    ceres::Problem& problem,
    const Graph& graph,
    const std::vector<int>& vertexToParameterIndexVec,
    const std::vector<double>& pressures,
    const std::vector<std::vector<Edge>>* incidentEdgesByVertex,
    std::ostream& logFile,
    double anchorWeight) {
    ventilation::native_pressure::forEachGaugeAnchor(
        [&](size_t index, double target, double weight) {
            problem.AddResidualBlock(createSoftAnchorConstraint(0, target, weight, 1), nullptr,
                                     const_cast<double*>(&pressures[index]));
        }, graph, vertexToParameterIndexVec, pressures, incidentEdgesByVertex, logFile, anchorWeight);
}

} // namespace PressureConstraints
