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
    struct HumidityTrial {
        bool floorBlocked = false;
        bool fanDone = false;
        bool rebase = false;
    };
    std::unordered_map<std::string, HumidityTrial> humidity;
    bool fanDone(const std::string& key) const {
        const auto it = humidity.find(key);
        return it != humidity.end() && it->second.fanDone;
    }
    std::unordered_map<std::string, SupplyHumidityStep> boundaryIterations;
    std::unordered_map<std::string, airflow::FanSpeedFixedPoint> fanSpeedFixedPoint;
};

// A retry must restore the control state that produced the network values.
// The state type decides which search histories survive rollback.
template<class Control>
struct TrialSnapshot {
    simulation::detail::CoupledNetworkRuntimeState network;
    Control control;

    void capture(const Graph& thermal, const Graph& vent, const Control& state) {
        network.capture(thermal, vent);
        control = state;
    }
    void restore(Graph& thermal, Graph& vent, Control& state) const {
        network.restore(thermal, vent);
        state = control;
    }
};

struct HumidityCandidateSnapshot : TrialSnapshot<AirconTrialState> {
    std::string key;
    double ratio = 0.0;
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
        for (const auto& k : keys) humidity[k].rebase = true;
        auto& trial = humidity[key];
        trial.floorBlocked = !next.on;
        trial.fanDone = next.fanTrialDone;
    }

    std::optional<HumidityCandidateSnapshot> candidate;

    void saveCandidate(const std::string& key, double ratio, const Graph& thermal, const Graph& vent) {
        if (!candidate) candidate.emplace();
        candidate->key = key;
        candidate->ratio = ratio;
        candidate->capture(thermal, vent, *this);
    }

    void clearTimestep() { *this = {}; }
};

// 再試行で戻すのは、求解中に変化する起動判定と前回の署名のみ。
struct AirconAttemptWarmState {
    std::unordered_set<std::string> startedOff;
    std::optional<std::uint64_t> prevAirconStateSig;
};

} // namespace aircon
