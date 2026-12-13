#include "aircon/aircon_onoff.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace aircon::onoff {

namespace {

constexpr std::uint32_t kBootstrapDurationSteps = std::numeric_limits<std::uint32_t>::max();

} // namespace

OnOffTimingLimits OnOffTimingLimits::fromSimulation(std::uint32_t minOn,
                                                    std::uint32_t minOff,
                                                    std::uint32_t controlInterval,
                                                    long timestepIndex) {
    OnOffTimingLimits limits;
    limits.minOnTimesteps = minOn;
    limits.minOffTimesteps = minOff;
    limits.controlIntervalTimesteps = controlInterval;
    limits.simulationTimestepIndex = timestepIndex;
    return limits;
}

void beginTimestepDuration(OnOffDurationState& state, bool currentlyOn) {
    (void)currentlyOn;
    if (!state.primed) {
        state.stepsInCurrentState = kBootstrapDurationSteps;
        state.primed = true;
        return;
    }
    if (state.stepsInCurrentState < kBootstrapDurationSteps) {
        ++state.stepsInCurrentState;
    }
}

void endTimestepDuration(OnOffDurationState& state, bool beganOn, bool endedOn) {
    if (beganOn != endedOn) {
        state.stepsInCurrentState = 1;
        state.primed = true;
    }
}

std::uint32_t resolveMinOnTimesteps(std::optional<std::uint32_t> perNode,
                                    std::uint32_t simulationDefault) {
    return perNode.has_value() ? *perNode : simulationDefault;
}

std::uint32_t resolveMinOffTimesteps(std::optional<std::uint32_t> perNode,
                                     std::uint32_t simulationDefault) {
    return perNode.has_value() ? *perNode : simulationDefault;
}

bool shouldThrottleOnOffControl(const OnOffTimingLimits& limits) {
    const auto interval = limits.controlIntervalTimesteps;
    if (interval < 2) return false;
    if (limits.simulationTimestepIndex < 0) return false;
    return (static_cast<unsigned long>(limits.simulationTimestepIndex) %
            static_cast<unsigned long>(interval)) != 0;
}

DurationGuardResult applyMinOnOffDuration(bool proposedOn,
                                          bool currentlyOn,
                                          const OnOffDurationState& state,
                                          std::uint32_t minOnTimesteps,
                                          std::uint32_t minOffTimesteps) {
    DurationGuardResult out;
    out.shouldBeOn = proposedOn;
    if (proposedOn == currentlyOn) return out;

    const std::uint32_t steps = state.stepsInCurrentState;
    if (currentlyOn && !proposedOn && minOnTimesteps > 0 && steps < minOnTimesteps) {
        out.shouldBeOn = true;
        out.held = true;
        return out;
    }
    if (!currentlyOn && proposedOn && minOffTimesteps > 0 && steps < minOffTimesteps) {
        out.shouldBeOn = false;
        out.held = true;
    }
    return out;
}

OnOffPolicy OnOffPolicy::make(bool idealRoomLoad,
                              double temperatureTolK,
                              double configuredRestartFloorK) {
    OnOffPolicy policy;
    policy.idealRoomLoad = idealRoomLoad;
    policy.restartBandFloorK = std::max(0.0, configuredRestartFloorK);
    // 信頼帯は再起動床と独立。入力で床を狭めても max(ε, 1 K) を維持する。
    policy.trustBandK = restartBandK(temperatureTolK, kQreqTrustBandK);
    policy.trustUsesProcessFlow = !idealRoomLoad;
    policy.allowMinProcess = !idealRoomLoad;
    return policy;
}

double restartBandK(double tolerance, double floorK) {
    const double floor = std::max(0.0, floorK);
    const double tol = std::max(0.0, tolerance);
    return std::max(tol, floor);
}

bool temperatureWouldRestart(AirconRequestedMode mode,
                             double freeTempC,
                             double targetTempC,
                             double bandK) {
    if (!std::isfinite(freeTempC) || !std::isfinite(targetTempC)) return false;
    const double diff = freeTempC - targetTempC;
    if (std::abs(diff) <= bandK) return false;
    if (mode == AirconRequestedMode::Cooling) return diff > 0.0;
    if (mode == AirconRequestedMode::Auto) return true;
  // HEATING / その他は暖房側（低温で再起動）
    return diff < 0.0;
}

const char* minCapacityModeKey(AirconRequestedMode currentMode, double requiredHeatW) {
    if (currentMode == AirconRequestedMode::Cooling) return "cooling";
    if (currentMode == AirconRequestedMode::Auto && requiredHeatW < 0.0) return "cooling";
    return "heating";
}

RequiredHeatTrust buildRequiredHeatTrust(double controlledRoomTempC,
                                         double effectivePreTempC,
                                         double requestedPreTempC,
                                         double setpointBandK,
                                         bool capacityLimited,
                                         std::optional<double> processFlowM3s) {
    RequiredHeatTrust trust;
    trust.nearEffectiveSetpoint =
        std::isfinite(effectivePreTempC) &&
        std::abs(controlledRoomTempC - effectivePreTempC) <= setpointBandK;
    trust.capacityLimited = capacityLimited;
    trust.effectiveDetunedFromRequest =
        std::isfinite(effectivePreTempC) && std::isfinite(requestedPreTempC) &&
        std::abs(effectivePreTempC - requestedPreTempC) > setpointBandK;
    if (processFlowM3s.has_value()) {
        trust.processFlowTooLow =
            !(*processFlowM3s > kMinMeaningfulProcessFlow);
    }
    return trust;
}

bool shouldUseRequiredHeat(bool currentlyOn,
                           double requiredHeatW,
                           const RequiredHeatTrust& trust) {
    return currentlyOn && std::isfinite(requiredHeatW) && trust.nearEffectiveSetpoint &&
           !trust.capacityLimited && !trust.effectiveDetunedFromRequest &&
           !trust.processFlowTooLow;
}

double resolveMinProcessHeatW(std::optional<double> qMinKW) {
    if (!qMinKW.has_value()) return 0.0;
    if (!std::isfinite(*qMinKW) || !(*qMinKW > 0.0)) return 0.0;
    return (*qMinKW) * 1000.0;
}

bool inMinProcessHoldBand(const char* minModeKey,
                          double requiredHeatW,
                          double minProcessHeatW,
                          double deadbandW,
                          bool previouslyHeld) {
    if (!std::isfinite(requiredHeatW) || !std::isfinite(minProcessHeatW)) return false;
    const double qTol = std::max(0.0, deadbandW);
    if (!(minProcessHeatW > qTol)) return false;
    const bool cooling = (minModeKey != nullptr && std::string(minModeKey) == "cooling");
    // 一度入ったら、同符号でデッドバンド超ならステップ内は出ない。
    // 風量を落とすと Qreq が増えるため、倍率の出口は固定点にならない。
    if (previouslyHeld) {
        return cooling ? (requiredHeatW < -qTol) : (requiredHeatW > qTol);
    }
    const double holdCeil = minProcessHoldCeilingW(minProcessHeatW);
    if (cooling) {
        return requiredHeatW < -qTol && requiredHeatW >= -holdCeil;
    }
    return requiredHeatW > qTol && requiredHeatW <= holdCeil;
}

double signedMinProcessHeatW(const char* minModeKey, double minProcessHeatW) {
    const bool cooling = (minModeKey != nullptr && std::string(minModeKey) == "cooling");
    return cooling ? -minProcessHeatW : minProcessHeatW;
}

MinProcessPlan planMinProcess(const OnOffPolicy& policy,
                              AirconRequestedMode currentMode,
                              double requiredHeatW,
                              std::optional<double> minProcessKW,
                              bool previouslyHeld,
                              double deadbandW) {
    MinProcessPlan plan;
    plan.modeKey = minCapacityModeKey(currentMode, requiredHeatW);
    if (!policy.allowMinProcess) return plan;
    plan.heatW = resolveMinProcessHeatW(minProcessKW);
    plan.hold = inMinProcessHoldBand(plan.modeKey, requiredHeatW, plan.heatW, deadbandW,
                                     previouslyHeld);
    return plan;
}

MinProcessPlan planMinProcessForCoolingDemand(double coolingDemandW,
                                              std::optional<double> minProcessKW,
                                              bool previouslyHeld,
                                              double deadbandW) {
    MinProcessPlan plan;
    plan.modeKey = "cooling";
    plan.heatW = resolveMinProcessHeatW(minProcessKW);
    // coolingDemandW は正の冷却量。hold 判定は符号付き Qreq（冷房は負）で行う。
    plan.hold = inMinProcessHoldBand(plan.modeKey, -coolingDemandW, plan.heatW, deadbandW,
                                     previouslyHeld);
    return plan;
}

bool shouldOverwriteRequiredHeat(const OnOffPolicy& policy,
                                 const MinProcessPlan& plan,
                                 bool humidityControlEnabled,
                                 bool isDuctCentral,
                                 bool decidedOn) {
    return policy.allowMinProcess && !humidityControlEnabled && !isDuctCentral && plan.hold &&
           decidedOn;
}

namespace {

bool demandKeepsOn(AirconRequestedMode mode,
                   double requiredHeatW,
                   double qOn) {
    switch (mode) {
        case AirconRequestedMode::Heating:
            return requiredHeatW > qOn;
        case AirconRequestedMode::Cooling:
            return requiredHeatW < -qOn;
        case AirconRequestedMode::Auto:
            return std::abs(requiredHeatW) > qOn;
        case AirconRequestedMode::Off:
        default:
            throw std::runtime_error(std::string("エアコンのモードが不正です: ") + toWireString(mode));
    }
}

Decision decideFromRequiredHeat(AirconRequestedMode mode,
                                double requiredHeatW,
                                double loadDeadbandW) {
    const double qTol = std::max(0.0, loadDeadbandW);
    Decision decision;
    decision.shouldBeOn = demandKeepsOn(mode, requiredHeatW, qTol);
    std::ostringstream detail;
    detail << "Qreq=" << requiredHeatW << "W";
    decision.detail = detail.str();
    return decision;
}

Decision decideFromTemperature(AirconRequestedMode mode,
                               bool currentlyOn,
                               double currentTemp,
                               double targetTemp,
                               double tolerance,
                               double restartBandFloorK) {
    Decision decision;
    if (!std::isfinite(currentTemp) || !std::isfinite(targetTemp)) {
        // 不正温度では状態を変えず、チャタリングや AUTO 誤起動を避ける。
        decision.shouldBeOn = currentlyOn;
        decision.detail = "T=nan";
        return decision;
    }
    const double bandK = restartBandK(tolerance, restartBandFloorK);
    const double diff = currentTemp - targetTemp;
    const bool withinBand = std::abs(diff) <= bandK;

    switch (mode) {
        case AirconRequestedMode::Heating:
            decision.shouldBeOn = withinBand ? currentlyOn : (diff < 0.0);
            break;
        case AirconRequestedMode::Cooling:
            decision.shouldBeOn = withinBand ? currentlyOn : (diff > 0.0);
            break;
        case AirconRequestedMode::Auto:
            decision.shouldBeOn = withinBand ? currentlyOn : true;
            break;
        case AirconRequestedMode::Off:
        default:
            throw std::runtime_error(std::string("エアコンのモードが不正です: ") + toWireString(mode));
    }

    std::ostringstream detail;
    detail << "T=" << currentTemp << "°C";
    decision.detail = detail.str();
    return decision;
}

} // namespace

Decision decide(AirconRequestedMode mode,
                bool currentlyOn,
                double currentTemp,
                double targetTemp,
                double tolerance,
                bool useRequiredHeat,
                double requiredHeatW,
                double loadDeadbandW,
                double restartBandFloorK) {
    if (useRequiredHeat && currentlyOn && std::isfinite(requiredHeatW)) {
        return decideFromRequiredHeat(mode, requiredHeatW, loadDeadbandW);
    }
    return decideFromTemperature(mode, currentlyOn, currentTemp, targetTemp, tolerance,
                                 restartBandFloorK);
}

std::string formatLog(const std::string& targetName,
                      bool currentlyOn,
                      bool shouldBeOn,
                      double targetTemp,
                      const std::string& detail) {
    std::ostringstream oss;
    if (shouldBeOn != currentlyOn) {
        const char* transition = currentlyOn ? "ON→OFF" : "OFF→ON";
        const char* action = shouldBeOn ? "起動" : "停止";
        oss << "　" << targetName << " エアコン " << transition << " (" << action << ")"
            << " : " << detail
            << ", 目標 " << targetTemp << "°C";
    } else {
        oss << "　" << targetName << " エアコン: "
            << (shouldBeOn ? "運転継続" : "停止維持")
            << " (" << detail
            << ", 目標 " << targetTemp << "°C)";
    }
    return oss.str();
}

} // namespace aircon::onoff