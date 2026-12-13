#pragma once

#include "core/ventilation/pressure_balance.h"

#include <iosfwd>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

class VentilationNetwork;

// 圧力マップからの流量評価と物理合否。流量式・許容値は変えない。
class PressureFlowEval {
public:
    PressureFlowEval(VentilationNetwork& network, std::ostream& logFile);

    double calculateTotalPressure(double pressure, double temperature, double height) const;

    PressureMap extractPressures(const std::vector<double>& pressures,
                                 const std::vector<std::string>& nodeNames) const;

    std::optional<double> calculateFlowForEdge(const PressureMap& pressureMap, Edge edge) const;

    std::optional<std::map<std::string, double>> calculateIndividualFlowRates(
        const PressureMap& pressureMap) const;

    ventilation::PressureSolutionEvaluation evaluatePressureSolution(
        const PressureMap& pressureMap,
        double massBalanceMaxAbs,
        bool keepBranchFlows = false,
        double massBalanceRelativeTolerance = 0.0) const;

    ventilation::InterfaceFlowConsistency evaluateInterfaceFlowConsistency(
        const PressureMap& pressureMap,
        const std::vector<std::pair<Edge, double>>& frozenFlows) const;

private:
    struct FlowComputationResult {
        FlowRateMap flows;
        ventilation::BranchFlowRateMap branchFlows;
        bool ok = true;
        std::string detail;
    };

    std::optional<double> calculatePressureDifference(
        const VertexProperties& sourceNode,
        const VertexProperties& targetNode,
        const EdgeProperties& edgeData,
        const PressureMap& pressureMap) const;
    FlowComputationResult calculateFlowRates(const PressureMap& pressureMap, bool keepBranchFlows) const;
    FlowBalanceMap verifyBalance(const FlowRateMap& flowRates) const;

    VentilationNetwork& network_;
    std::ostream& logFile_;
};
