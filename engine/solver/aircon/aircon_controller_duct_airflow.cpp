#include "aircon/aircon_controller.h"
#include "aircon/aircon_capacity.h"
#include "aircon/aircon_airflow.h"
#include "aircon/hvac_options.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_humidity_control.h"
#include "aircon/aircon_network_utils.h"

#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "utils/utils.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {
struct DuctCorrection {
    const VertexProperties& nodeProps;
    OperationMode mode;
    double currentFlow, targetFlow;
    bool boosted;

    bool applyTo(VentilationNetwork& ventNetwork, aircon::AirconTimestepSearches& state,
                 aircon::airflow::HeatingFanSpeedSearch* search, std::ostream& logs, bool& fanPresent) const {
        const double flowTol = std::max({aircon::airflow::kMinCircuitFlowTolM3s, aircon::airflow::kAbsFlowMatchM3s * 0.1,
                                         std::max({targetFlow, currentFlow, aircon::airflow::kAbsFlowSnapM3s}) *
                                         aircon::airflow::kFanRatioTol});

        // ファン枝があれば速度比だけを載せ、固定風量は触らない。無いときだけ vol を書く。
        // 設定温度制御の風量補正では、実風量が目標に近くても曲線を照合する。
        auto* heatingSearch = nodeProps.current_mode == AirconRequestedMode::Heating &&
            nodeProps.aircon_control_state != AirconControlState::CapacityLimited ? search : nullptr;
        const bool searchWasActive = heatingSearch && heatingSearch->ownsSpeed();
        const bool setpoint = nodeProps.aircon_control_state == AirconControlState::SetpointControlled;
        const bool checkCurve = aircon::DuctOptions{}.refineFan &&
            targetFlow > 0.0 && setpoint &&
            !boosted;
        const bool flowMatched = std::abs(currentFlow - targetFlow) <= aircon::airflow::kAbsFlowMatchM3s;
        if (flowMatched && !searchWasActive && !checkCurve) return false;
        aircon::airflow::DuctCentralFlowWrite write;
        write.fixedFlowTolM3s = flowTol;
        write.fanUpdate = aircon::airflow::FanSpeedUpdate::Damped;
        write.search = heatingSearch;
        write.fixedPoint = &state.fanSpeedFixedPoint[nodeProps.key];
        write.fanPresent = &fanPresent;
        write.requireIntakeForFixedFlow = true;
        // Matching flow alone does not establish that the fan curve is correct.
        const auto apply = flowMatched && !searchWasActive
            ? aircon::airflow::updateDuctCentralFanAffinity
            : aircon::airflow::applyDuctCentralTargetFlow;
        const bool changed = apply(ventNetwork, nodeProps, mode, targetFlow, write);
        if (heatingSearch && !searchWasActive && heatingSearch->ownsSpeed())
            writeDomainLog(logs, "空調", nodeProps.key + " 暖房ファン速度探索に切替");
        if (changed && fanPresent && mode == OperationMode::Cooling && setpoint &&
            nodeProps.required_heat_w < 0 && !boosted) {
            auto it = state.boundaryIterations.find(nodeProps.key);
            if (it != state.boundaryIterations.end()) it->second.afterFanUpdate();
        }
        return changed;
    }
};
} // namespace

bool AirconController::checkAndAdjustDuctCentralAirflow(ThermalNetwork& thermalNetwork,
                                                        VentilationNetwork& ventNetwork,
                                                        const FlowRateMap& flowRates,
                                                        std::ostream& logs,
                                                        std::vector<AirconStateProposal>* outProposals,
                                                        aircon::airflow::HeatingFanSpeedSearch* search) {
    bool adjustmentMade = false;

    for (const auto& airconKey : getAirconKeys()) {
        auto& nodeProps = thermalNetwork.getNode(airconKey);
        if (!aircon::airflow::isDuctCentralModel(nodeProps)) {
            continue;
        }

        if (!nodeProps.on) {
            const auto mode = aircon::network_utils::fanMode(nodeProps);
            bool changed = aircon::airflow::applyDuctCentralTargetFlow(
                ventNetwork, nodeProps, mode, std::max(nodeProps.vol_zero, nodeProps.aircon_step.duct_fan_only_m3s),
                {});
            if (changed) {
                adjustmentMade = true;
                if (outProposals) {
                    auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
                    proposal.reasons = AirconRecomputeReason::AirflowChanged;
                    outProposals->push_back(std::move(proposal));
                }
            }
            continue;
        }

        if (aircon::humidity_control::enabled(nodeProps) ||
            aircon::humidity_control::idealRoomLoad(nodeProps)) {
            // Humidistat: hold airflow during room/coil search.
            // Ideal room load: no equipment airflow tracking (loads only).
            continue;
        }

        auto context = prepareRuntimeContext(airconKey, thermalNetwork, nodeProps, flowRates);
        const auto loads = evaluateLoads(context, nodeProps);
        const double measuredHeatW = aircon::latent::totalHeatCapacity(loads);

        double controlledRoomTemp = context.validData.setTemp;
        if (!nodeProps.set_node.empty()) {
            (void)aircon::network_utils::tryGetTempFromThermalNetwork(
                thermalNetwork, nodeProps.set_node, controlledRoomTemp);
        }
        const auto heatBasis = aircon::airflow::selectFlowHeatBasis(
            nodeProps, context.operationMode, loads.sensibleHeatCapacity, controlledRoomTemp,
            nodeProps.aircon_step.aircon_flow_unmet_boost);
        nodeProps.aircon_step.aircon_flow_unmet_boost = heatBasis.unmetBoost;
        double heatForFlowW = heatBasis.heatW;
        const bool capacityBoost = timestep_.capacityFlowBoost.count(airconKey) != 0;
        if (capacityBoost) {
            if (auto maximum = aircon::capacity::resolveMaxHeatCapacity(nodeProps, context.operationMode))
                heatForFlowW = *maximum;
        }
        const bool useExogenousHeatForFlow = heatBasis.exogenous;

        bool heldAtMinimumFlow = false;
        const double minProcessHeatW = aircon::airflow::minimumProcessHeatW(nodeProps, context.operationMode);
        auto targetFlowOpt = aircon::airflow::computeTargetFlowFromProcessedHeat(
            nodeProps, context.operationMode, heatForFlowW, nodeProps.vol_zero, minProcessHeatW,
            &heldAtMinimumFlow);
        if (!targetFlowOpt) {
            continue;
        }
        // ON/OFFのホールド状態はcontrolAllAirconsだけが更新する。
        // 極小目標は 0 にスナップし、0.00→0.00 の再計算ループを防ぐ。
        // flowRates 側に数値残差が残っても、実質ゼロ同士なら更新しない。
        double targetFlow = *targetFlowOpt;
        if (targetFlow < aircon::airflow::kAbsFlowSnapM3s) {
            targetFlow = 0.0;
        }
        const double currentFlow = std::isfinite(context.fanFlowRate) ? std::abs(context.fanFlowRate) : 0.0;
        const DuctCorrection correction{nodeProps, context.operationMode, currentFlow, targetFlow,
                                        heatBasis.unmetBoost || capacityBoost};
        bool fanPresent = false;
        if (!correction.applyTo(ventNetwork, timestep_, search, logs, fanPresent)) continue;
        adjustmentMade = true;
        std::ostringstream oss;
        oss << "　" << airconKey
            << " DUCT_CENTRAL風量補正: 基準熱量(" << heatBasis.label << ")="
            << std::fixed << std::setprecision(2) << heatForFlowW << "W"
            << " (計測全熱=" << measuredHeatW << "W)"
            << (fanPresent ? ", ファン速度比を更新" : "")
            << ", 風量 " << context.fanFlowRate << "→" << targetFlow << " m3/s"
            << (heldAtMinimumFlow ? ", 最低風量維持" : "")
            << ", 再計算要求";
        writeDomainLog(logs, "空調", oss.str());

        if (outProposals) {
            auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
            proposal.processedHeatW = measuredHeatW;
            if (useExogenousHeatForFlow) {
                proposal.maxCapacityW = heatForFlowW;
                proposal.hasMaxCapacity = true;
            }
            proposal.currentFlowRate = context.fanFlowRate;
            proposal.proposedFlowRate = targetFlow;
            proposal.reasons = AirconRecomputeReason::AirflowChanged;
            outProposals->push_back(std::move(proposal));
        }
    }
    return adjustmentMade;
}
