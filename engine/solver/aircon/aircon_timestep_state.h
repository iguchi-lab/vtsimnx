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

namespace aircon {

// 1 時間ステップのあいだだけ持つ空調探索。メンバを足しても clear / capture / restore
// は構造体代入のまま。humidityAirflowSearch だけは候補の tried を残すので復元後に戻す。
// ノードの探索は VertexProperties::aircon_step。運転状態は copy が別途写す。
struct AirconTimestepSearches {
    std::unordered_map<std::string, onoff::OnOffHoldState> onOffHold;
    capacity::CapacityBracketMap capacityLimitBracket;
    std::unordered_set<std::string> capacityFlowBoost;
    std::unordered_set<std::string> capacityRecoveryAttempted;
    std::unordered_set<std::string> humidityFloorBlocked;
    std::unordered_set<std::string> humidityFanTrialDone;
    std::unordered_set<std::string> humiditySearchRebase;
    std::unordered_map<std::string, SupplyHumidityStep> boundaryIterations;
    std::unordered_map<std::string, operating_point::AirflowSearch> humidityAirflowSearch;
    std::unordered_map<std::string, airflow::FanSpeedFixedPoint> fanSpeedFixedPoint;
    bool disableHumidityWarmStart = false;

    void clearTimestep() { *this = {}; }

    void captureTrial(AirconTimestepSearches& out) const { out = *this; }

    void restoreTrial(const AirconTimestepSearches& in) {
        auto kept = std::move(humidityAirflowSearch);
        *this = in;
        humidityAirflowSearch = std::move(kept);
    }
};

// 時間段階をまたいで残し、やり直しでは開始時点へ戻す。
struct AirconAttemptWarmState {
    std::unordered_map<std::string, AirconRequestedMode> lastAppliedMode;
    // スケジュール起動の時刻を OFF から解き始めた機器。一度 ON になるか時刻が進むと外す。
    std::unordered_set<std::string> startedOff;
    std::unordered_map<std::string, double> humidityAirflowWarmRatio;
    std::unordered_map<std::string, onoff::OnOffDurationState> onOffDuration;
    std::unordered_map<std::string, bool> onOffDurationBeganOn;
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
