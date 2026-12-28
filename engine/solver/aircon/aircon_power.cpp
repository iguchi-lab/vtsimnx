#include "core/coupling_options.h"
#include "aircon/aircon_controller.h"
#include "aircon/aircon_humidity_control.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_airflow.h"
#include "aircon/aircon_network_utils.h"
#include "network/thermal_network.h"
#include "archenv/include/archenv.h"
#include "acmodel/duct_central_model.h"
#include "simulation_error.h"
#include "utils/utils.h"
#include <charconv>
#include <iostream>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace {
// Roundoff-sized positive coil heat (e.g. from T_in - T_out) must not
// enter the compressor efficiency curve. This cutoff is only for power
// reporting at numerical zero; it does not change load, control or balance.
constexpr double kCompressorNumericalZeroW = 1e-9;

// No default extrapolation. The requested upper bound is a study limit,
// not a change to the manufacturer's operating domain.
bool allowHotDuctInlet(double inlet) {
    const char* raw = std::getenv("VTSIMNX_DUCT_COOLING_EXTRAPOLATION_MAX_C");
    if (!raw || !std::isfinite(inlet)) return false;
    const std::string_view value(raw);
    double maximum = 0.;
    const auto parsed = std::from_chars(value.data(), value.data()+value.size(), maximum);
    return parsed.ec == std::errc{} && parsed.ptr == value.data()+value.size() &&
           std::isfinite(maximum) && inlet <= maximum;
}

void prepareHumidity(acmodel::InputData& input, bool heating, const VertexProperties& nodeProps,
                     const std::string& airconKey, const char* mk, std::ostream& logs, bool warnMissing) {
    bool usedFallbackEx = false;
    bool usedFallbackIn = false;
    if (!(input.X_ex > 0.0)) {
        usedFallbackEx = true;
        input.X_ex = heating ? archenv::jis::X_H_EX : archenv::jis::X_C_EX;
    }
    if (!(input.X_in > 0.0)) {
        usedFallbackIn = true;
        input.X_in = heating ? archenv::jis::X_H_IN : archenv::jis::X_C_IN;
    }
    if (warnMissing && (usedFallbackEx || usedFallbackIn)) {
        std::ostringstream warn;
        warn << "　　[WARN] エアコン湿度入力が不足のためJIS条件で補完: " << airconKey
             << " [" << mk << "]";
        if (usedFallbackIn) warn << " in_node=" << nodeProps.in_node << " X_in=JIS";
        if (usedFallbackEx) warn << " outside_node=" << nodeProps.outside_node << " X_ex=JIS";
        writeDomainLog(logs, "空調", warn.str());
    }
}

void logSaturation(std::ostream& logs, const std::string& airconKey,
                   const aircon::latent::LatentProcessResult& loads, double outlet) {
    std::ostringstream warn;
    warn << "　　[WARN] 顕熱優先の吹出飽和制約を適用: " << airconKey
         << " RH(model)=" << std::fixed << std::setprecision(2) << loads.unboundedSupplyRhPercent
         << "% -> RH(out)=" << std::fixed << std::setprecision(2) << loads.supplyRhPercent
         << "% (Tout=" << outlet << "°C, X_out=" << loads.supplyX
         << ", T_coil=" << loads.coilTemp << "°C, X_coil=" << loads.coilX << ")";
    writeDomainLog(logs, "空調", warn.str());
}

// The source RAC polynomial is not modified. When it returns finite
// nonpositive power during cool-outdoor cooling, use the rated COP as
// an explicitly marked estimate, NOT a validated low-temperature model.
// Other failures and out-of-range temperatures still stop the run.
void applyRatedCoolingEstimate(acmodel::COPResult& result, const VertexProperties& node,
                               double totalHeatW) {
    const double ratedQ = node.ac_spec.at("Q").at("cooling").at("rtd").get<double>();
    const double ratedP = node.ac_spec.at("P").at("cooling").at("rtd").get<double>();
    if (!(std::isfinite(ratedQ) && ratedQ > 0. && std::isfinite(ratedP) && ratedP > 0.)) return;
    const double cop = ratedQ / ratedP;
    const double estimated = totalHeatW / (1000. * cop);
    if (!(std::isfinite(cop) && cop > 0. && std::isfinite(estimated) && estimated > 0.)) return;
    result.COP = cop;
    result.power = estimated;
    result.valid = true;
}

void logRatedEstimate(std::ostream& logs, int verbosity, const std::string& airconKey,
                      const acmodel::InputData& input, double totalHeatW, const acmodel::COPResult& result) {
    std::ostringstream warning;
    warning << "[WARN] rac_cooling_power_rated_cop_estimate unit=" << airconKey
            << " T_ex=" << input.T_ex << " T_in=" << input.T_in
            << " Q_W=" << totalHeatW
            << " raw_W=" << *result.nonPositiveRacCoolingPowerKw * 1000.
            << " estimated_W=" << result.power * 1000. << " rated_COP=" << result.COP << "\n";
    logs << warning.str();
    if (verbosity <= 0 && &logs != &std::cerr) std::cerr << warning.str();
}

} // namespace

std::pair<double, double> AirconController::estimatePowerAndCOPForAircon(
    const std::string& airconKey,
    ThermalNetwork& thermalNetwork,
    const VertexProperties& nodeProps,
    const FlowRateMap& flowRates,
    std::ostream& logs,
    bool logDetail,
    double* ratedCopEstimateW) const {
    // Ideal room load reports Qs/Ql only; equipment power is out of scope.
    if (aircon::humidity_control::idealRoomLoad(nodeProps)) return {0.0, 0.0};
    auto context = prepareRuntimeContext(airconKey, thermalNetwork, nodeProps, flowRates);
    auto* model = getModel(airconKey);
    const auto loads = evaluateLoads(context, nodeProps);
    if (nodeProps.model == "IDEAL")
        return {nodeProps.on ? loads.reheatCapacity / nodeProps.reheat_cop : 0.0, 0.0};
    if (!model) throw std::runtime_error("初期化済みモデルがありません");
    // No compressor load: account only for intentional ventilation and reheat.
    const double totalHeatW = aircon::latent::totalHeatCapacity(loads);
    if (!nodeProps.on || !(totalHeatW > kCompressorNumericalZeroW)) {
        double fanPowerW = 0.0;
        if (auto* duct = dynamic_cast<acmodel::DuctCentralModel*>(model)) {
            // A stopped fan may still admit passive pressure-driven flow.
            // Only intentional powered ventilation consumes fan electricity.
            if (nodeProps.on || nodeProps.vol_zero > 0.0 || nodeProps.aircon_step.duct_fan_only_m3s > 0.)
                fanPowerW = 1000.0 * duct->estimateFanPower(
                    modeKey(nodeProps.on ? context.operationMode : aircon::network_utils::fanMode(nodeProps)), context.airFlowRate);
        }
        if (logDetail && logVerbosity_ >= 1) {
            std::ostringstream detail;
            detail << "　　エアコン電力計算: " << airconKey
                   << " [" << modeKey(context.operationMode) << "]"
                   << " 圧縮機停止、送風電力=" << fanPowerW << "W"
                   << " 再熱=" << (nodeProps.on ? loads.reheatCapacity / nodeProps.reheat_cop : 0.0) << "W COP=0";
            writeDomainLog(logs, "空調", detail.str());
        }
        return {fanPowerW + (nodeProps.on ? loads.reheatCapacity / nodeProps.reheat_cop : 0.0), 0.0};
    }
    // 出力・COP 計算はグラフ状態を変更しない（supplyX 適用は外側ループ側）
    const char* const mk = modeKey(context.operationMode);
    acmodel::InputData input =
        aircon::latent::buildAcmodelInput(context.validData,
                                          loads.sensibleHeatCapacity, loads.latentHeatCapacity,
                                          context.airFlowRate, mk, &nodeProps.ac_spec);

    const bool heating = isHeating(context.operationMode);
    prepareHumidity(input, heating, nodeProps, airconKey, mk, logs, logDetail && logVerbosity_ >= 1);
    if (logDetail && logVerbosity_ >= 1 && loads.saturationLimited)
        logSaturation(logs, airconKey, loads, context.validData.airconTemp);
    auto* duct = dynamic_cast<acmodel::DuctCentralModel*>(model);
    const bool cycle = duct && coupling_options::cycling() &&
        nodeProps.control_mode == AirconControlMode::TemperaturePriority && loads.reheatCapacity == 0.;
    bool extrapolate = false;
    if (!model->isValidOperatingCondition(input.T_ex, input.T_in)) {
        const auto range = model->operatingTemperatureRange();
        std::ostringstream msg;
        msg << "運転条件が電力モデルの適用温度範囲外です: model=" << nodeProps.model
            << ", mode=" << mk << ", in_node=" << nodeProps.in_node
            << ", outside_node=" << nodeProps.outside_node
            << std::fixed << std::setprecision(6)
            << ", 室内側温度=" << input.T_in << "°C（適用範囲 " << range.indoorMin << "〜" << range.indoorMax << "°C）"
            << ", 外気温度=" << input.T_ex << "°C（適用範囲 " << range.outdoorMin << "〜" << range.outdoorMax << "°C）"
            << std::setprecision(2) << ", 処理熱量=" << totalHeatW << "W";
        extrapolate = duct && !cycle && std::string_view(mk) == "cooling" &&
            input.T_in > range.indoorMax && input.T_ex >= range.outdoorMin &&
            input.T_ex <= range.outdoorMax && allowHotDuctInlet(input.T_in);
        if (!extrapolate) throw std::runtime_error(msg.str());
        if (logDetail) {
            const auto warning = "[WARN] duct_cooling_power_extrapolated unit=" + airconKey +
                                 " " + msg.str() + "\n";
            logs << warning;
            if (logVerbosity_ <= 0 && &logs != &std::cerr) std::cerr << warning;
        }
    }
    auto result = extrapolate ? duct->estimateCoolingCOP(input)
                : cycle ? duct->estimateCyclingCOP(mk, input) : model->estimateCOP(mk, input);
    if (logVerbosity_ >= 2) {
        for (const auto& msg : result.logMessages) {
            writeDomainLog(logs, "空調", msg);
        }
    }
    if (!result.valid && result.nonPositiveRacCoolingPowerKw &&
        !heating && input.T_ex < input.T_in && nodeProps.model == "RAC") {
        applyRatedCoolingEstimate(result, nodeProps, totalHeatW);
        if (result.valid) {
            if (logDetail) logRatedEstimate(logs, logVerbosity_, airconKey, input, totalHeatW, result);
            if (ratedCopEstimateW) *ratedCopEstimateW = result.power * 1000.;
        }
    }
    if (!result.valid || !std::isfinite(result.power) || !(result.power > 0.0) ||
        !std::isfinite(result.COP) || result.COP < 0.0) {
        throw std::runtime_error("COP推定に失敗しました: model=" + nodeProps.model +
            ", T_in=" + std::to_string(input.T_in) + ", T_ex=" + std::to_string(input.T_ex) +
            ", Q_W=" + std::to_string(totalHeatW) + ", flow_m3s=" + std::to_string(input.V_inner));
    }
    const double powerW = result.power * 1000.0 + loads.reheatCapacity / nodeProps.reheat_cop;
    const double combinedCOP = powerW > 0.0 ? totalHeatW / powerW : 0.0;
    if (logDetail && logVerbosity_ >= 1) {
        std::ostringstream detail;
        detail << "　　エアコン電力計算: " << airconKey
               << " [" << modeKey(context.operationMode) << "]"
               << " 顕熱=" << std::fixed << std::setprecision(2) << loads.sensibleHeatCapacity << "W"
               << " 潜熱=" << std::fixed << std::setprecision(2) << loads.latentHeatCapacity << "W"
               << " 合計=" << std::fixed << std::setprecision(2) << aircon::latent::totalHeatCapacity(loads) << "W"
               << " 風量=" << context.airFlowRate << "m³/s"
               << " 外気=" << context.validData.outdoorTemp << "°C"
               << " 室内=" << context.validData.indoorTemp << "°C"
               << " COP=" << result.COP
               << " 電力=" << powerW << "W";
        writeDomainLog(logs, "空調", detail.str());
    }
    return {powerW, loads.reheatCapacity > 0.0 ? combinedCOP : result.COP};
}

AirconController::PowerOutputs AirconController::evaluatePowerOutputs(
    ThermalNetwork& thermalNetwork, const FlowRateMap& flowRates, std::ostream& logs, bool logDetail) const {
    const auto& keys = getAirconKeys();
    PowerOutputs out{std::vector<double>(keys.size()), std::vector<double>(keys.size()),
                     std::vector<double>(keys.size())};
    for (size_t i = 0; i < keys.size(); ++i) {
        const std::string& airconKey = keys[i];
        const auto& nodeProps = thermalNetwork.getGraph()[unitVertex(thermalNetwork, i)];
        if (!nodeProps.on && !aircon::airflow::isDuctCentralModel(nodeProps)) {
            continue;
        }
        try {
            const auto [powerW, cop] = estimatePowerAndCOPForAircon(
                airconKey, thermalNetwork, nodeProps, flowRates, logs, logDetail,
                &out.ratedCopEstimateW[i]);
            out.powerW[i] = powerW;
            out.cop[i] = cop;
        } catch (const std::exception& e) {
            throw simulation::Error(simulation::ErrorCode::AirconPowerFailed,
                "Aircon power evaluation failed: " + airconKey + " - " + e.what());
        }
    }
    return out;
}

AirconController::PowerOutputs AirconController::collectPowerOutputs(
    ThermalNetwork& network, const FlowRateMap& flows, std::ostream& logs) const {
    // 詳細ログは機器モデルが両方の呼出しで出力する。従来の順序と件数を維持する。
    if (logVerbosity_ >= 2) {
        auto out = evaluatePowerOutputs(network, flows, logs, true);
        out.cop = calculateCOPValues(network, flows, logs);
        return out;
    }
    return evaluatePowerOutputs(network, flows, logs, true);
}

std::vector<double> AirconController::calculatePowerValues(ThermalNetwork& thermalNetwork,
                                                           const FlowRateMap& flowRates,
                                                           std::ostream& logs) const {
    return evaluatePowerOutputs(thermalNetwork, flowRates, logs, true).powerW;
}

std::vector<double> AirconController::calculateCOPValues(ThermalNetwork& thermalNetwork,
                                                         const FlowRateMap& flowRates,
                                                         std::ostream& logs) const {
    return evaluatePowerOutputs(thermalNetwork, flowRates, logs, false).cop;
}

