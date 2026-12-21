#include "core/ventilation/air_density.h"
#include "core/ventilation/pressure_constraints.h"
#include "core/ventilation/newton_branches.h"
#include "core/ventilation/flow_calculation.h"
#include "core/ventilation/flow_jacobian.h"
#include "core/ventilation/mass_flow.h"
#include "utils/utils.h"

#include <ceres/ceres.h>
#include <boost/range/iterator_range.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// 密度計算は pressure_solver.cpp にある free 関数を利用
double calculateDensity(double temperature);

namespace {

// Production residual layout: one scalar Ceres block per incident unknown
// pressure (and optional opening flow). Dense all-pressure blocks were removed
// once sparse/scalar production callers were the only path (Issue #153).
class FlowBalanceConstraintImpl final : public ceres::CostFunction, public ventilation::NewtonBalance {
public:
    FlowBalanceConstraintImpl(
        const std::vector<Vertex>& vertices, bool singleNode, const Graph& graph,
        const std::vector<int>& vertexToParameterIndexVec,
        const std::vector<std::vector<Edge>>& incidentEdgesByVertex,
        const std::vector<double>* densityByVertex, size_t numParameters,
        const std::vector<Edge>* openingEdges = nullptr)
        : graph_(graph), densityByVertex_(densityByVertex),
          numParameters_(numParameters), mass_(ventilation::flow_curve::massBalance()) {
        const std::unordered_set<Vertex> members(vertices.begin(), vertices.end());
        for (auto v : vertices) {
            for (auto edge : incidentEdgesByVertex[static_cast<size_t>(v)]) {
                const auto s = boost::source(edge, graph);
                const auto t = boost::target(edge, graph);
                const bool out = members.count(s) != 0;
                const bool in = members.count(t) != 0;
                if (!out && !in) continue;
                if (!singleNode && out == in) continue;
                int si = vertexToParameterIndexVec[static_cast<size_t>(s)];
                int ti = vertexToParameterIndexVec[static_cast<size_t>(t)];
                // Preserve the node residual's supernode/self-loop convention.
                if (singleNode && si >= 0 && si == ti) continue;
                const auto& ep = graph[edge];
                const auto law = FlowCalculation::resolveFlowLaw(ep);
                if (law == FlowCalculation::FlowLaw::Disabled ||
                    law == FlowCalculation::FlowLaw::FixedVolume) {
                    si = ti = -1;
                }
                int flowIndex = -1;
                if (openingEdges != nullptr) {
                    auto opening = std::find(openingEdges->begin(), openingEdges->end(), edge);
                    if (opening != openingEdges->end()) {
                        flowIndex = static_cast<int>(numParameters_ + (opening - openingEdges->begin()));
                        parameterIndices_.push_back(flowIndex);
                        si = ti = -1;
                    }
                }
                std::optional<ventilation::flow_curve::GapLaw> gap;
                if (law == FlowCalculation::FlowLaw::Gap) gap.emplace(ep);
                terms_.push_back({edge, s, t, si, ti, out, in, law, flowIndex, gap});
                if (si >= 0) parameterIndices_.push_back(si);
                if (ti >= 0) parameterIndices_.push_back(ti);
            }
        }
        std::sort(parameterIndices_.begin(), parameterIndices_.end());
        parameterIndices_.erase(std::unique(parameterIndices_.begin(), parameterIndices_.end()),
                                parameterIndices_.end());
        set_num_residuals(1);
        mutable_parameter_block_sizes()->assign(parameterIndices_.size(), 1);
        auto localIndex = [&](int index) {
            return index < 0 ? -1 : static_cast<int>(std::lower_bound(
                parameterIndices_.begin(), parameterIndices_.end(), index) - parameterIndices_.begin());
        };
        for (auto& term : terms_) {
            term.sourceIndex = localIndex(term.sourceIndex);
            term.targetIndex = localIndex(term.targetIndex);
            term.flowIndex = localIndex(term.flowIndex);
        }
    }

    // Problem owns the cost function after this call. Pressures must not resize
    // and the graph's topology / enabled / fixed-flow state, gap a/n and the
    // flow-curve runtime tuning must stay unchanged during this solve. A new
    // problem is built for each pressure solve/stage.
    void addToProblem(ceres::Problem& problem, const std::vector<double>& pressures,
                      std::vector<double>* openingFlows = nullptr) {
        std::vector<double*> blocks;
        blocks.reserve(parameterIndices_.size());
        for (int index : parameterIndices_) {
            const auto block = static_cast<size_t>(index);
            if (block < pressures.size()) {
                blocks.push_back(const_cast<double*>(&pressures.at(block)));
            } else {
                blocks.push_back(&openingFlows->at(block - pressures.size()));
            }
        }
        problem.AddResidualBlock(this, nullptr, blocks);
    }

    std::vector<int> bindBranches(ventilation::BranchRegistry& registry,
                                  const std::vector<double*>& parameters) const override {
        std::vector<int> slots;
        slots.reserve(terms_.size());
        for (const auto& term : terms_) {
            int slot = 0;
            if (term.sourceIndex >= 0 && term.targetIndex >= 0 && term.flowIndex < 0) {
                // Distinguish parallel branches, even when both endpoints coincide.
                const ventilation::BranchBinding binding{static_cast<int>(registry.size()) + 1,
                    parameters[term.sourceIndex], parameters[term.targetIndex], densityByVertex_, mass_};
                const auto [it, inserted] = registry.emplace(&graph_[term.edge], binding);
                const auto& first = it->second;
                if (inserted) slot = first.slot;
                else if (first.source == binding.source && first.target == binding.target &&
                         first.densities == binding.densities && first.mass == binding.mass)
                    slot = -first.slot;
            }
            slots.push_back(slot);
        }
        return slots;
    }

    bool Evaluate(double const* const* parameters, double* residuals,
                  double** jacobians) const override {
        return evaluateTerms<false>(parameters, residuals, jacobians, nullptr, nullptr);
    }

    bool evaluateNewton(double const* const* parameters, double* residuals, double** jacobians,
                        const int* slots, ventilation::BranchValue* values) const override {
        return evaluateTerms<true>(parameters, residuals, jacobians, slots, values);
    }

private:
    template<bool Shared>
    bool evaluateTerms(double const* const* parameters, double* residuals, double** jacobians,
                       const int* slots, ventilation::BranchValue* values) const {
        if (jacobians != nullptr) {
            for (size_t i = 0; i < parameterIndices_.size(); ++i) {
                if (jacobians[i] != nullptr) jacobians[i][0] = 0.0;
            }
        }
        auto pressure = [&](Vertex v, int index) {
            if (index < 0) return graph_[v].current_p;
            return parameters[index][0];
        };
        auto addJacobian = [&](int index, double value) {
            if (index < 0 || jacobians == nullptr) return;
            if (jacobians[index] != nullptr) jacobians[index][0] += value;
        };
        // mass: r̃ = Σṁ/ρ0。各枝の Q と ∂Q/∂p に ṁ/(ρ0·Q) を掛ける（体積収支では掛けない）。
        double inflow = 0.0;
        double outflow = 0.0;
        for (const auto& term : terms_) {
            const int slot = Shared ? *slots++ : 0;
            if (term.flowIndex >= 0) {
                double q = parameters[term.flowIndex][0];
                double ratio = 1.0;
                if (mass_) {
                    ratio = ventilation::massFlowRatio(
                        term.law, q, dryDensityAt(term.source), dryDensityAt(term.target));
                    q *= ratio;
                }
                if (term.out) outflow += q;
                if (term.in) inflow += q;
                addJacobian(term.flowIndex, term.in ? ratio : -ratio);
                continue;
            }
            double q = 0.0;
            double derivative = 0.0;
            if (slot < 0) {
                const auto& value = values[-slot - 1];
                q = value.flow;
                derivative = value.derivative;
            } else {
                const auto& ep = graph_[term.edge];
                const double sourceDensity = densityAt(term.source);
                const double targetDensity = densityAt(term.target);
                const double sTotal = pressure(term.source, term.sourceIndex)
                    - sourceDensity * archenv::GRAVITY * ep.h_from;
                const double tTotal = pressure(term.target, term.targetIndex)
                    - targetDensity * archenv::GRAVITY * ep.h_to;
                const double dp = sTotal - tTotal;
                if (term.gap) {
                    // 歩幅の判定で求めた値を、同じ圧力でのヤコビアンの評価に使い回す。
                    if (!(dp == term.gapPressure)) {
                        term.gapFlow = term.gap->evaluate(dp);
                        term.gapPressure = dp;
                    }
                    const auto& gap = term.gapFlow;
                    q = gap.flow;
                    derivative = gap.derivative;
                } else if (mass_) {
                    const double rhoK = ventilation::coefficientDensity(dp, sourceDensity, targetDensity);
                    q = FlowCalculation::calculateUnifiedFlow(dp, ep, term.law, rhoK);
                    if (jacobians != nullptr) {
                        derivative = FlowJacobianCommon::calculateJacobian(dp, ep, term.law, rhoK);
                    }
                } else {
                    q = FlowCalculation::calculateUnifiedFlow(dp, ep, term.law);
                    if (jacobians != nullptr) {
                        derivative = FlowJacobianCommon::calculateJacobian(dp, ep, term.law);
                    }
                }
                if (mass_) {
                    const double ratio =
                        ventilation::massFlowRatio(term.law, q, dryDensityAt(term.source), dryDensityAt(term.target));
                    q *= ratio;
                    derivative *= ratio;
                }
                if (slot > 0) values[slot - 1] = {q, derivative};
            }
            if (term.out) outflow += q;
            if (term.in) inflow += q;
            if (jacobians != nullptr) {
                if (term.out) {
                    addJacobian(term.sourceIndex, -derivative);
                    addJacobian(term.targetIndex, derivative);
                }
                if (term.in) {
                    addJacobian(term.sourceIndex, derivative);
                    addJacobian(term.targetIndex, -derivative);
                }
            }
        }
        residuals[0] = inflow - outflow;
        return true;
    }

private:
    struct Term {
        Edge edge;
        Vertex source, target;
        int sourceIndex, targetIndex;
        bool out, in;
        FlowCalculation::FlowLaw law;
        int flowIndex;
        std::optional<ventilation::flow_curve::GapLaw> gap;
        // 直前の圧力差とその流量。残差ブロックは 1 つの枝集合を専有し、同時には評価されない。
        mutable double gapPressure = std::numeric_limits<double>::quiet_NaN();
        mutable ventilation::flow_curve::GapFlow gapFlow{};
    };
    const Graph& graph_;
    const std::vector<double>* densityByVertex_;
    size_t numParameters_;
    bool mass_;
    std::vector<Term> terms_;
    std::vector<int> parameterIndices_;

    double dryDensityAt(Vertex v) const {
        return ventilation::dryFromPressureDensity(densityAt(v), graph_[v].current_x);
    }

    double densityAt(Vertex v) const {
        return densityByVertex_ != nullptr ? (*densityByVertex_)[static_cast<size_t>(v)]
                                          : ventilation::pressureDensity(graph_[v].current_t, graph_[v].current_x);
    }
};

class OpeningPressureConstraint final : public ceres::CostFunction {
public:
    OpeningPressureConstraint(const Graph& graph, Edge edge, bool sourceUnknown, bool targetUnknown)
        : coefficient_(ventilation::flow_curve::openingCoefficient(graph[edge])),
          reverseCoefficient_(coefficient_) {
        const auto& source = graph[boost::source(edge, graph)];
        const auto& target = graph[boost::target(edge, graph)];
        fixedSource_ = source.current_p;
        fixedTarget_ = target.current_p;
        const double sourceDensity = ventilation::pressureDensity(source.current_t, source.current_x);
        const double targetDensity = ventilation::pressureDensity(target.current_t, target.current_x);
        sourceHead_ = sourceDensity * archenv::GRAVITY * graph[edge].h_from;
        targetHead_ = targetDensity * archenv::GRAVITY * graph[edge].h_to;
        if (ventilation::flow_curve::massBalance()) {
            // 風上は補助流量の符号で決める（正: source 側）。
            coefficient_ = ventilation::flow_curve::openingCoefficient(
                graph[edge], ventilation::coefficientDensity(1.0, sourceDensity, targetDensity));
            reverseCoefficient_ = ventilation::flow_curve::openingCoefficient(
                graph[edge], ventilation::coefficientDensity(-1.0, sourceDensity, targetDensity));
        }
        sourceIndex_ = sourceUnknown ? 1 : -1;
        targetIndex_ = targetUnknown ? (sourceUnknown ? 2 : 1) : -1;
        set_num_residuals(1);
        mutable_parameter_block_sizes()->assign(1 + sourceUnknown + targetUnknown, 1);
    }

    bool Evaluate(double const* const* p, double* residual, double** jacobian) const override {
        const auto drop = ventilation::flow_curve::invertOpeningFlow(
            p[0][0], p[0][0] >= 0.0 ? coefficient_ : reverseCoefficient_);
        const double source = sourceIndex_ < 0 ? fixedSource_ : p[sourceIndex_][0];
        const double target = targetIndex_ < 0 ? fixedTarget_ : p[targetIndex_][0];
        residual[0] = (source - sourceHead_) - (target - targetHead_) - drop.pressure;
        if (jacobian) {
            if (jacobian[0]) jacobian[0][0] = -drop.derivative;
            if (sourceIndex_ >= 0 && jacobian[sourceIndex_]) jacobian[sourceIndex_][0] = 1.0;
            if (targetIndex_ >= 0 && jacobian[targetIndex_]) jacobian[targetIndex_][0] = -1.0;
        }
        return std::isfinite(residual[0]);
    }

private:
    double coefficient_;
    double reverseCoefficient_;
    double fixedSource_, fixedTarget_, sourceHead_, targetHead_;
    int sourceIndex_, targetIndex_;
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
        const double* pressures = parameters[0];
        double p = pressures[parameterIndex_];
        residuals[0] = weight_ * (p - targetPressure_);

        if (jacobians && jacobians[0]) {
            std::fill(jacobians[0], jacobians[0] + static_cast<int>(numParameters_), 0.0);
            jacobians[0][parameterIndex_] = weight_;
        }
        return true;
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
    const size_t vCount = static_cast<size_t>(boost::num_vertices(graph));
    if (vCount == 0 || pressures.empty()) {
        return;
    }

    auto isPressureCouplingEdge = [](const EdgeProperties& ep) {
        if (!ep.current_enabled || FlowCalculation::isFixedVolumeFlowEdge(ep)) {
            return false;
        }
        return ep.type == "simple_opening" || ep.type == "gap" ||
               ep.type == "fan" || ep.type == "pressure_loss";
    };

    std::vector<int> parent(static_cast<int>(vCount));
    for (int i = 0; i < static_cast<int>(vCount); ++i) {
        parent[static_cast<size_t>(i)] = i;
    }
    std::function<int(int)> find = [&](int x) {
        if (parent[static_cast<size_t>(x)] != x) {
            parent[static_cast<size_t>(x)] = find(parent[static_cast<size_t>(x)]);
        }
        return parent[static_cast<size_t>(x)];
    };
    auto unite = [&](int a, int b) {
        a = find(a);
        b = find(b);
        if (a != b) {
            parent[static_cast<size_t>(b)] = a;
        }
    };

    for (auto e : boost::make_iterator_range(boost::edges(graph))) {
        if (!isPressureCouplingEdge(graph[e])) {
            continue;
        }
        unite(static_cast<int>(boost::source(e, graph)), static_cast<int>(boost::target(e, graph)));
    }

    struct CompInfo {
        bool hasFixedPressure = false;
        bool hasUnknown = false;
        int anchorParam = -1;
        double anchorTarget = 0.0;
        std::string anchorKey;
        bool hasPressureCoupling = false;
        double fixedFlowBalanceAbsMax = 0.0;
    };
    std::unordered_map<int, CompInfo> comps;

    for (auto e : boost::make_iterator_range(boost::edges(graph))) {
        if (!isPressureCouplingEdge(graph[e])) {
            continue;
        }
        comps[find(static_cast<int>(boost::source(e, graph)))].hasPressureCoupling = true;
    }

    for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
        const int root = find(static_cast<int>(v));
        auto& info = comps[root];
        const auto& node = graph[v];
        if (!node.calc_p) {
            info.hasFixedPressure = true;
            continue;
        }
        const int param = (static_cast<size_t>(v) < vertexToParameterIndexVec.size())
                              ? vertexToParameterIndexVec[static_cast<size_t>(v)]
                              : -1;
        if (param < 0) {
            continue;
        }
        info.hasUnknown = true;
        if (info.anchorParam < 0) {
            info.anchorParam = param;
            info.anchorTarget = (static_cast<size_t>(param) < pressures.size() &&
                                 std::isfinite(pressures[static_cast<size_t>(param)]))
                                    ? pressures[static_cast<size_t>(param)]
                                    : (std::isfinite(node.current_p) ? node.current_p : 0.0);
            info.anchorKey = node.key;
        }
    }

    if (incidentEdgesByVertex != nullptr) {
        for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
            const auto& node = graph[v];
            if (!node.calc_p) {
                continue;
            }
            const int root = find(static_cast<int>(v));
            auto it = comps.find(root);
            if (it == comps.end() || it->second.hasPressureCoupling) {
                continue;
            }
            double bal = 0.0;
            if (static_cast<size_t>(v) < incidentEdgesByVertex->size()) {
                for (Edge e : (*incidentEdgesByVertex)[static_cast<size_t>(v)]) {
                    const auto& ep = graph[e];
                    if (!ep.current_enabled || !FlowCalculation::isFixedVolumeFlowEdge(ep)) {
                        continue;
                    }
                    const Vertex sv = boost::source(e, graph);
                    const double q = ep.current_vol;
                    bal += (sv == v) ? -q : q;
                }
            }
            it->second.fixedFlowBalanceAbsMax =
                std::max(it->second.fixedFlowBalanceAbsMax, std::abs(bal));
        }
    }

    int anchorsAdded = 0;
    for (const auto& kv : comps) {
        const CompInfo& info = kv.second;
        if (!info.hasUnknown) {
            continue;
        }
        if (!info.hasPressureCoupling) {
            if (info.fixedFlowBalanceAbsMax > 1e-12) {
                writeDomainLog(logFile, "圧力",
                         "[WARN] 固定流量のみの成分で体積流量収支が不整合 | maxAbs=" +
                             std::to_string(info.fixedFlowBalanceAbsMax));
            }
            continue;
        }
        if (info.hasFixedPressure || info.anchorParam < 0) {
            continue;
        }
        problem.AddResidualBlock(
            createSoftAnchorConstraint(
                0,
                info.anchorTarget,
                anchorWeight,
                1),
            nullptr,
            const_cast<double*>(&pressures[static_cast<size_t>(info.anchorParam)]));
        ++anchorsAdded;
        writeDomainLog(logFile, "圧力",
                 "[INFO] 圧力ゲージ固定: 成分に固定圧境界がないため soft anchor を追加 | node=" +
                     info.anchorKey + " | target_p=" + std::to_string(info.anchorTarget));
    }
    if (anchorsAdded > 0) {
        writeDomainLog(logFile, "圧力",
                 "[INFO] 圧力ゲージ固定: soft anchor 数=" + std::to_string(anchorsAdded));
    }
}

} // namespace PressureConstraints
