#include "core/coupling_options.h"
#include "aircon/aircon_controller.h"
#include "aircon/aircon_spec_validation.h"
#include "aircon/aircon_humidity_control.h"
#include "aircon/aircon_tolerances.h"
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
#include <optional>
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
    const bool usedFallbackEx = !(input.X_ex > 0.0);
    const bool usedFallbackIn = !(input.X_in > 0.0);
    if (usedFallbackEx) input.X_ex = heating ? archenv::jis::X_H_EX : archenv::jis::X_C_EX;
    if (usedFallbackIn) input.X_in = heating ? archenv::jis::X_H_IN : archenv::jis::X_C_IN;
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

// The humidistat has solved a dry-return mixing trial with zero requested
// coil duty. Its temperature root is accepted at kTempBandK, not at
// floating-point roundoff. Do not enter the compressor model for that
// residual; genuine sensible, latent and reheat requests retain their loads.
bool settledDryFanTrial(const VertexProperties& unit, const AirconValidationData& data,
                        const aircon::latent::LatentProcessResult& loads, bool fanTrialDone) {
    return fanTrialDone && unit.aircon_step.humidity_overcool_hold &&
        aircon::humidity_control::enabled(unit) &&
        !unit.aircon_step.humidity_demand &&
        loads.latentHeatCapacity == 0. && loads.reheatCapacity == 0. &&
        std::abs(data.indoorX - loads.supplyX) <= aircon::tol::kDryCoilX &&
        std::abs(data.indoorTemp - data.airconTemp) <= aircon::tol::kTempBandK;
}

bool compressorRequired(const VertexProperties& unit, const AirconValidationData& data,
                        const aircon::latent::LatentProcessResult& loads,
                        double totalHeatW, bool duct, bool fanTrialDone) {
    return unit.on && totalHeatW > kCompressorNumericalZeroW &&
        !(duct && settledDryFanTrial(unit, data, loads, fanTrialDone));
}

// A stopped duct may admit passive flow. Only a commanded fan consumes power.
double fanOnlyPowerW(acmodel::DuctCentralModel* duct, const VertexProperties& unit,
                     const char* runningMode, double flow) {
    if (!duct || !(unit.on || unit.vol_zero > 0. || unit.aircon_step.duct_fan_only_m3s > 0.)) return 0.;
    const auto mode = unit.on ? runningMode : modeKey(aircon::network_utils::fanMode(unit));
    return 1000. * duct->estimateFanPower(mode, flow);
}

// The source RAC polynomial is not modified. When it returns finite
// nonpositive power during cool-outdoor cooling, use the rated COP as
// an explicitly marked estimate, NOT a validated low-temperature model.
// Other failures and out-of-range temperatures still stop the run.
bool applyRatedCoolingEstimate(acmodel::COPResult& result, const VertexProperties& node,
                               const acmodel::InputData& input, bool heating, double totalHeatW) {
    if (result.valid || !result.nonPositiveRacCoolingPowerKw || heating ||
        !(input.T_ex < input.T_in) || node.model != "RAC") return false;
    const double ratedQ = node.ac_spec.at("Q").at("cooling").at("rtd").get<double>();
    const double ratedP = node.ac_spec.at("P").at("cooling").at("rtd").get<double>();
    if (!(aircon::finitePositive(ratedQ) && aircon::finitePositive(ratedP))) return false;
    const double cop = ratedQ / ratedP;
    const double estimated = totalHeatW / (1000. * cop);
    if (!(aircon::finitePositive(cop) && aircon::finitePositive(estimated))) return false;
    result.COP = cop;
    result.power = estimated;
    result.valid = true;
    return true;
}

void writePowerWarning(std::ostream& logs, int verbosity, const std::string& message) {
    logs << message;
    if (verbosity <= 0 && &logs != &std::cerr) std::cerr << message;
}

void logRatedEstimate(std::ostream& logs, int verbosity, const std::string& airconKey,
                      const acmodel::InputData& input, double totalHeatW, const acmodel::COPResult& result) {
    std::ostringstream warning;
    warning << "[WARN] rac_cooling_power_rated_cop_estimate unit=" << airconKey
            << " T_ex=" << input.T_ex << " T_in=" << input.T_in
            << " Q_W=" << totalHeatW
            << " raw_W=" << *result.nonPositiveRacCoolingPowerKw * 1000.
            << " estimated_W=" << result.power * 1000. << " rated_COP=" << result.COP << "\n";
    writePowerWarning(logs, verbosity, warning.str());
}

// Empty for in-range operation. An out-of-range input either fails or
// returns the warning for the explicitly permitted cooling extrapolation.
std::optional<std::string> checkOperatingRange(acmodel::AirconSpec& model, const VertexProperties& nodeProps,
                                const acmodel::InputData& input, const char* mk,
                                double totalHeatW, bool allowExtrapolation) {
    if (model.isValidOperatingCondition(input.T_ex, input.T_in)) return {};
    const auto range = model.operatingTemperatureRange();
    std::ostringstream msg;
    msg << "運転条件が電力モデルの適用温度範囲外です: model=" << nodeProps.model
        << ", mode=" << mk << ", in_node=" << nodeProps.in_node
        << ", outside_node=" << nodeProps.outside_node
        << std::fixed << std::setprecision(6)
        << ", 室内側温度=" << input.T_in << "°C（適用範囲 " << range.indoorMin << "〜" << range.indoorMax << "°C）"
        << ", 外気温度=" << input.T_ex << "°C（適用範囲 " << range.outdoorMin << "〜" << range.outdoorMax << "°C）"
        << std::setprecision(2) << ", 処理熱量=" << totalHeatW << "W";
    if (allowExtrapolation && input.T_in > range.indoorMax && input.T_ex >= range.outdoorMin &&
        input.T_ex <= range.outdoorMax && allowHotDuctInlet(input.T_in)) return msg.str();
    throw std::runtime_error(msg.str());
}

void requireValidPower(const acmodel::COPResult& result, const VertexProperties& nodeProps,
                       const acmodel::InputData& input, double totalHeatW) {
    if (!result.valid || !aircon::finitePositive(result.power) || !aircon::finiteNonnegative(result.COP)) {
        throw std::runtime_error("COP推定に失敗しました: model=" + nodeProps.model +
            ", T_in=" + std::to_string(input.T_in) + ", T_ex=" + std::to_string(input.T_ex) +
            ", Q_W=" + std::to_string(totalHeatW) + ", flow_m3s=" + std::to_string(input.V_inner));
    }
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
    const double reheatW = nodeProps.on ? loads.reheatCapacity / nodeProps.reheat_cop : 0.0;
    if (nodeProps.model == "IDEAL") return {reheatW, 0.0};
    if (!model) throw std::runtime_error("初期化済みモデルがありません");
    auto* duct = dynamic_cast<acmodel::DuctCentralModel*>(model);
    const char* const mk = modeKey(context.operationMode);
    const bool detailEnabled = logDetail && logVerbosity_ >= 1;
    // No compressor load: account only for intentional ventilation and reheat.
    const double totalHeatW = aircon::latent::totalHeatCapacity(loads);
    if (!compressorRequired(nodeProps, context.validData, loads, totalHeatW,
                            duct != nullptr, timestep_.humidityFanTrialDone.count(airconKey) != 0)) {
        const double fanPowerW = fanOnlyPowerW(duct, nodeProps, mk, context.airFlowRate);
        if (detailEnabled) {
            std::ostringstream detail;
            detail << "　　エアコン電力計算: " << airconKey
                   << " [" << mk << "]"
                   << " 圧縮機停止、送風電力=" << fanPowerW << "W"
                   << " 再熱=" << reheatW << "W COP=0";
            writeDomainLog(logs, "空調", detail.str());
        }
        return {fanPowerW + reheatW, 0.0};
    }
    // 出力・COP 計算はグラフ状態を変更しない（supplyX 適用は外側ループ側）
    acmodel::InputData input =
        aircon::latent::buildAcmodelInput(context.validData,
                                          loads.sensibleHeatCapacity, loads.latentHeatCapacity,
                                          context.airFlowRate, mk, &nodeProps.ac_spec);

    const bool heating = isHeating(context.operationMode);
    prepareHumidity(input, heating, nodeProps, airconKey, mk, logs, detailEnabled);
    if (detailEnabled && loads.saturationLimited)
        logSaturation(logs, airconKey, loads, context.validData.airconTemp);
    const bool cycle = duct && coupling_options::cycling() &&
        nodeProps.control_mode == AirconControlMode::TemperaturePriority && loads.reheatCapacity == 0.;
    const auto warning = checkOperatingRange(*model, nodeProps, input, mk, totalHeatW,
                                             duct && !cycle && !heating);
    if (warning && logDetail) {
        const auto line = "[WARN] duct_cooling_power_extrapolated unit=" + airconKey + " " + *warning + "\n";
        writePowerWarning(logs, logVerbosity_, line);
    }
    auto result = warning ? duct->estimateCoolingCOP(input)
                : cycle ? duct->estimateCyclingCOP(mk, input) : model->estimateCOP(mk, input);
    if (logVerbosity_ >= 2)
        for (const auto& msg : result.logMessages) writeDomainLog(logs, "空調", msg);
    if (applyRatedCoolingEstimate(result, nodeProps, input, heating, totalHeatW)) {
        if (logDetail) logRatedEstimate(logs, logVerbosity_, airconKey, input, totalHeatW, result);
        if (ratedCopEstimateW) *ratedCopEstimateW = result.power * 1000.;
    }
    requireValidPower(result, nodeProps, input, totalHeatW);
    const double powerW = result.power * 1000.0 + reheatW;
    const double combinedCOP = powerW > 0.0 ? totalHeatW / powerW : 0.0;
    if (detailEnabled) {
        std::ostringstream detail;
        detail << "　　エアコン電力計算: " << airconKey
               << " [" << mk << "]"
               << " 顕熱=" << std::fixed << std::setprecision(2) << loads.sensibleHeatCapacity << "W"
               << " 潜熱=" << loads.latentHeatCapacity << "W"
               << " 合計=" << totalHeatW << "W"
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
    auto out = evaluatePowerOutputs(network, flows, logs, true);
    if (logVerbosity_ >= 2) out.cop = calculateCOPValues(network, flows, logs);
    return out;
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

