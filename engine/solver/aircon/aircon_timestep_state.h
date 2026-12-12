#pragma once

#include "aircon/aircon_capacity.h"
#include "aircon/aircon_onoff.h"
#include "aircon/aircon_operating_point.h"
#include "simulation_runtime_state.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace aircon {

// 1 時間ステップのあいだだけ持つ空調探索。ノード属性のホールド類は
// resetAirconTimestepNodeState / copyAirconTimestepNodeState。
// ここへ項目を足すときは clearTimestep と captureTrial/restoreTrial も同じメンバにする。
struct AirconTimestepSearches {
    std::unordered_map<std::string, onoff::OnOffHoldState> onOffHold;
    capacity::CapacityBracketMap capacityLimitBracket;
    std::unordered_set<std::string> capacityFlowBoost;
    std::unordered_set<std::string> capacityRecoveryAttempted;
    std::unordered_set<std::string> humidityFloorBlocked;
    std::unordered_set<std::string> humidityFanTrialDone;
    std::unordered_set<std::string> humiditySearchRebase;
    struct BoundaryIteration {
        double x = 0.0;
        double residual = 0.0;
        double setpoint = std::numeric_limits<double>::quiet_NaN();
        double flow = 0.0;
        std::string regime;
    };
    std::unordered_map<std::string, BoundaryIteration> boundaryIterations;
    std::unordered_map<std::string, operating_point::AirflowSearch> humidityAirflowSearch;
    bool disableHumidityWarmStart = false;

    void clearTimestep() {
        onOffHold.clear();
        capacityLimitBracket.clear();
        capacityFlowBoost.clear();
        capacityRecoveryAttempted.clear();
        humidityFloorBlocked.clear();
        humidityFanTrialDone.clear();
        humiditySearchRebase.clear();
        boundaryIterations.clear();
        humidityAirflowSearch.clear();
        disableHumidityWarmStart = false;
    }

    // 湿度風量候補の棄却で戻す探索。humidityAirflowSearch は tried を残すので含めない。
    void captureTrial(AirconTimestepSearches& out) const {
        out.onOffHold = onOffHold;
        out.capacityLimitBracket = capacityLimitBracket;
        out.capacityFlowBoost = capacityFlowBoost;
        out.capacityRecoveryAttempted = capacityRecoveryAttempted;
        out.humidityFloorBlocked = humidityFloorBlocked;
        out.humidityFanTrialDone = humidityFanTrialDone;
        out.humiditySearchRebase = humiditySearchRebase;
        out.boundaryIterations = boundaryIterations;
        out.disableHumidityWarmStart = disableHumidityWarmStart;
        out.humidityAirflowSearch.clear();
    }

    void restoreTrial(const AirconTimestepSearches& in) {
        onOffHold = in.onOffHold;
        capacityLimitBracket = in.capacityLimitBracket;
        capacityFlowBoost = in.capacityFlowBoost;
        capacityRecoveryAttempted = in.capacityRecoveryAttempted;
        humidityFloorBlocked = in.humidityFloorBlocked;
        humidityFanTrialDone = in.humidityFanTrialDone;
        humiditySearchRebase = in.humiditySearchRebase;
        boundaryIterations = in.boundaryIterations;
        disableHumidityWarmStart = in.disableHumidityWarmStart;
    }
};

// 時間段階をまたいで残し、やり直しでは開始時点へ戻す。
struct AirconAttemptWarmState {
    std::unordered_map<std::string, std::string> lastAppliedMode;
    std::unordered_map<std::string, double> humidityAirflowWarmRatio;
    std::uint64_t prevAirconStateSig = 0;
    bool havePrevAirconStateSig = false;
};

struct HumidityCandidateSnapshot {
    bool initialWarmStart = false;
    std::string key;
    double ratio = 0.0;
    simulation::detail::CoupledNetworkRuntimeState network;
    AirconTimestepSearches trial;
};

} // namespace aircon
