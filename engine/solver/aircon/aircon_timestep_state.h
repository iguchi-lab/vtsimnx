#pragma once

#include "aircon/aircon_capacity.h"
#include "aircon/aircon_onoff.h"
#include "aircon/aircon_operating_point.h"
#include "aircon/fan_speed_fixed_point.h"
#include "aircon/supply_humidity_step.h"
#include "simulation_runtime_state.h"
#include "types/aircon_mode_enums.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace aircon {

// 風量候補の棄却時に戻す制御状態。ノードごとの値はネットワーク側で保持する。
struct AirconTrialState {
    std::unordered_map<std::string, onoff::OnOffHoldState> onOffHold;
    capacity::CapacityBracketMap capacityLimitBracket;
    std::unordered_set<std::string> capacityFlowBoost;
    std::unordered_set<std::string> capacityRecoveryAttempted;
    std::unordered_set<std::string> humidityFloorBlocked;
    std::unordered_set<std::string> humidityFanTrialDone;
    std::unordered_set<std::string> humiditySearchRebase;
    std::unordered_map<std::string, SupplyHumidityStep> boundaryIterations;
    std::unordered_map<std::string, airflow::FanSpeedFixedPoint> fanSpeedFixedPoint;
};

struct HumidityCandidateSnapshot {
    std::string key;
    double ratio = 0.0;
    simulation::detail::CoupledNetworkRuntimeState network;
    AirconTrialState trial;
};

// 風量探索は候補をまたぐ。試した比率と未試行の候補を保存・復元の対象から外す。
struct AirconTimestepSearches : AirconTrialState {
    std::unordered_map<std::string, operating_point::AirflowSearch> humidityAirflowSearch;

    // Changing a flow invalidates the capacity interval and the shared
    // humidity response. Keep other units’ local fan and boundary histories.
    void beginAirflowTrial(const std::string& key, const operating_point::AirflowPoint& next,
                           const std::vector<std::string>& keys) {
        capacityLimitBracket.clear();
        onOffHold.erase(key);
        capacityFlowBoost.erase(key);
        capacityRecoveryAttempted.erase(key);
        boundaryIterations.erase(key);
        humiditySearchRebase.insert(keys.begin(), keys.end());
        if (next.on) humidityFloorBlocked.erase(key);
        else humidityFloorBlocked.insert(key);
        if (next.fanTrialDone) humidityFanTrialDone.insert(key);
        else humidityFanTrialDone.erase(key);
    }

    std::optional<HumidityCandidateSnapshot> candidate;

    HumidityCandidateSnapshot& saveCandidate(const std::string& key, double ratio) {
        if (!candidate) candidate.emplace();
        candidate->key = key;
        candidate->ratio = ratio;
        captureTrial(candidate->trial);
        return *candidate;
    }

    void clearTimestep() { *this = {}; }
    void captureTrial(AirconTrialState& out) const { out = *this; }
    void restoreTrial(const AirconTrialState& in) { AirconTrialState::operator=(in); }
};

// 再試行で戻すのは、求解中に変化する起動判定と前回の署名のみ。
struct AirconAttemptWarmState {
    std::unordered_set<std::string> startedOff;
    std::optional<std::uint64_t> prevAirconStateSig;
};

} // namespace aircon
