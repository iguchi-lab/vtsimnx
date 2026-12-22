#include "simulation_error.h"
#include "core/auto_hvac.h"
#include "network/humidity_network.h"
#include "aircon/aircon_controller.h"
#include "aircon/aircon_onoff.h"
#include "aircon/aircon_capacity.h"
#include "aircon/aircon_airflow.h"
#include "aircon/aircon_tolerances.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_humidity_control.h"
#include "aircon/aircon_network_utils.h"
#include "aircon/aircon_saturation.h"

#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "archenv/include/archenv.h"
#include "core/thermal/thermal_moist_air.h"
#include "utils/utils.h"
#include "acmodel/acmodel.h"
#include "acmodel/duct_central_model.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iomanip>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace {
aircon::airflow::HeatingFanSpeedSearch* selectFlowSearch(
        const VertexProperties& unit, aircon::airflow::HeatingFanSpeedSearch* search) {
    if (!search || unit.aircon_control_state == AirconControlState::CapacityLimited) return nullptr;
    return (unit.current_mode == AirconRequestedMode::Heating || search->numericalRecoveryActive())
        ? search : nullptr;
}

bool ownsFlowSearch(const aircon::airflow::HeatingFanSpeedSearch* search) {
    return search && (search->ownsSpeed() || search->numericalRecoveryActive());
}
}

bool AirconController::checkAndAdjustDuctCentralAirflow(ThermalNetwork& thermalNetwork,
                                                        VentilationNetwork& ventNetwork,
                                                        const FlowRateMap& flowRates,
                                                        std::ostream& logs,
                                                        bool* supplyHumidityChanged,
                                                        double humidityAbsTol,
                                                        std::vector<AirconStateProposal>* outProposals,
                                                        aircon::airflow::HeatingFanSpeedSearch* search) const {
    bool adjustmentMade = false;
    (void)supplyHumidityChanged;
    (void)humidityAbsTol;

    for (const auto& airconKey : getAirconKeys()) {
        auto& nodeProps = thermalNetwork.getNode(airconKey);
        if (!aircon::airflow::isDuctCentralModel(nodeProps)) {
            continue;
        }

        if (!nodeProps.on) {
            const auto mode = aircon::network_utils::fanMode(nodeProps);
            bool changed = aircon::airflow::applyDuctCentralTargetFlow(
                ventNetwork, nodeProps, mode, std::max(nodeProps.vol_zero, nodeProps.aircon_step.duct_fan_only_m3s),
                aircon::airflow::kFanRatioTol, aircon::airflow::kCircuitFlowTolM3s);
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
        const auto loads = aircon::latent::estimateLatentProcess(
            context.validData, context.operationMode, context.heatCapacity, context.airFlowRate,
            nodeProps, moistEnthalpyEnabled_);
        AirconRecomputeReason unitReasons = AirconRecomputeReason::None;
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
        if (timestep_.capacityFlowBoost.count(airconKey)) {
            std::string source;
            if (auto maximum = aircon::capacity::resolveMaxHeatCapacity(nodeProps, context.operationMode, source))
                heatForFlowW = *maximum;
        }
        const bool useExogenousHeatForFlow = heatBasis.exogenous;

        bool heldAtMinimumFlow = false;
        double minProcessHeatW = 0.0;
        if (const auto* spec = nodeProps.getAirconSpec()) {
            const char* modeKeyStr =
                (context.operationMode == OperationMode::Cooling) ? "cooling" : "heating";
            if (const auto qMinKW = spec->getMinProcess(modeKeyStr)) {
                if (*qMinKW > 0.0) minProcessHeatW = *qMinKW * 1000.0;
            }
        }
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
        const double flowTol = std::max({aircon::airflow::kMinCircuitFlowTolM3s, aircon::airflow::kAbsFlowMatchM3s * 0.1,
                                         std::max({targetFlow, currentFlow, aircon::airflow::kAbsFlowSnapM3s}) *
                                         aircon::airflow::kFanRatioTol});

        // ファン枝があれば速度比だけを載せ、固定風量は触らない。無いときだけ vol を書く。
        // 既定では実風量が目標に近ければ更新を省く。βの設定温度制御では曲線も照合する。
        bool fanPresent = false;
        bool edgeUpdated = false;
        auto* heatingSearch = selectFlowSearch(nodeProps,search);
        const bool searchWasActive = ownsFlowSearch(heatingSearch);
        const bool checkCurve = aircon::airflow::refineDuctFan() &&
            targetFlow > 0.0 && nodeProps.aircon_control_state == AirconControlState::SetpointControlled &&
            !heatBasis.unmetBoost && !timestep_.capacityFlowBoost.count(airconKey);
        const bool flowMatched = std::abs(currentFlow - targetFlow) <= aircon::airflow::kAbsFlowMatchM3s;
        if (!flowMatched || searchWasActive || checkCurve) {
            aircon::airflow::DuctCentralFlowWrite write;
            write.ratioTol = aircon::airflow::kFanRatioTol;
            write.fixedFlowTolM3s = flowTol;
            write.fanUpdate = aircon::airflow::FanSpeedUpdate::Damped;
            write.search = heatingSearch;
            write.fixedPoint = &timestep_.fanSpeedFixedPoint[airconKey];
            write.fanPresent = &fanPresent;
            write.requireIntakeForFixedFlow = true;
            // A fan delivers the pressure-network operating point, not the design command.
            // Even if those flows happen to coincide, check the load-derived P-Q curve.
            if (flowMatched && !searchWasActive) {
                edgeUpdated = aircon::airflow::updateDuctCentralFanAffinity(
                    ventNetwork, nodeProps, context.operationMode, airconKey, targetFlow,
                    write.ratioTol, &fanPresent, write.fanUpdate, heatingSearch, write.fixedPoint);
            } else {
                edgeUpdated = aircon::airflow::applyDuctCentralTargetFlow(
                    ventNetwork, nodeProps, context.operationMode, targetFlow, write);
            }
            if (heatingSearch && !searchWasActive && heatingSearch->ownsSpeed()) {
                writeDomainLog(logs, "空調", airconKey + " 暖房ファン速度探索に切替");
            }
        }

        if (!edgeUpdated) {
            if (outProposals && unitReasons != AirconRecomputeReason::None) {
                auto proposal = makeAirconStateProposalBase(airconKey, nodeProps);
                proposal.processedHeatW = measuredHeatW;
                if (useExogenousHeatForFlow) {
                    proposal.maxCapacityW = heatForFlowW;
                    proposal.hasMaxCapacity = true;
                }
                proposal.currentFlowRate = context.fanFlowRate;
                proposal.proposedFlowRate = targetFlow;
                proposal.reasons = unitReasons;
                outProposals->push_back(std::move(proposal));
            }
            continue;
        }

        adjustmentMade = true;
        unitReasons |= AirconRecomputeReason::AirflowChanged;
        // Re-evaluate the wet boundary only after the network has solved
        // the new fan curve. Keep the heat basis and fan law unchanged.
        if (fanPresent && context.operationMode == OperationMode::Cooling &&
            nodeProps.aircon_control_state == AirconControlState::SetpointControlled &&
            nodeProps.required_heat_w < 0 && !heatBasis.unmetBoost &&
            !timestep_.capacityFlowBoost.count(airconKey)) {
            auto it = timestep_.boundaryIterations.find(airconKey);
            if (it != timestep_.boundaryIterations.end()) it->second.afterFanUpdate();
        }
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
            proposal.reasons = unitReasons;
            outProposals->push_back(std::move(proposal));
        }
    }
    return adjustmentMade;
}
