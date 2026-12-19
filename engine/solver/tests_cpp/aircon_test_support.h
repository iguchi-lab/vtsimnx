#pragma once

// test_aircon_*.cpp が共有する最小ハーネスと空調テスト用の部品。

#include <iostream>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>

#include "aircon/aircon_controller.h"
#include "aircon/aircon_timestep_state.h"
#include "aircon/aircon_airflow.h"
#include "aircon/aircon_capacity.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_network_utils.h"
#include "aircon/aircon_operation_mode.h"
#include "aircon/aircon_saturation.h"
#include "archenv/include/archenv.h"
#include "core/thermal/thermal_moist_air.h"
#include "core/thermal/thermal_solver_linear_direct.h"
#include "network/thermal_network.h"
#include "network/humidity_network.h"
#include "network/ventilation_network.h"
#include "simulation_error.h"
#include "simulation_runner_helpers.h"

#include <sstream>
#include <boost/range/iterator_range.hpp>

#include <unordered_map>
#include <utility>

namespace aircon_test {

// モック登録はテストでのみ使用。実機の initializeModels は変更しない。
class TestController final : public AirconController {
public:
    void setTestVerbosity(int level) { logVerbosity_ = level; }

    void registerModelForTesting(const std::string& airconKey,
                                 std::unique_ptr<acmodel::AirconSpec> model) {
        airconModels[airconKey] = std::move(model);
        if (std::find(airconKeysOrdered_.begin(), airconKeysOrdered_.end(), airconKey) ==
            airconKeysOrdered_.end()) {
            airconKeysOrdered_.push_back(airconKey);
            std::sort(airconKeysOrdered_.begin(), airconKeysOrdered_.end());
        }
        airconKeysCacheInitialized_ = true;
    }
};

inline int g_failures = 0;

inline void fail(const std::string& msg) {
    ++g_failures;
    std::cerr << "[FAIL] " << msg << "\n";
}

inline void expectTrue(bool cond, const std::string& msg) {
    if (!cond) fail(msg);
}

inline void expectNear(double actual, double expected, double tol, const std::string& msg) {
    const double diff = std::abs(actual - expected);
    if (!(diff <= tol)) {
        fail(msg + " (actual=" + std::to_string(actual) + ", expected=" + std::to_string(expected) +
             ", diff=" + std::to_string(diff) + ", tol=" + std::to_string(tol) + ")");
    }
}

inline int finish() {
    if (g_failures == 0) {
        std::cout << "[OK] all tests passed\n";
        return 0;
    }
    std::cerr << "[NG] failures=" << g_failures << "\n";
    return 1;
}

struct CallRecord {
    std::string mode;
    acmodel::InputData input;
};

class FakeAirconModel final : public acmodel::AirconSpec {
public:
    explicit FakeAirconModel(int* callCount, std::vector<CallRecord>* history)
        : acmodel::AirconSpec(nlohmann::json::object()), callCount_(callCount), history_(history) {}

    acmodel::COPResult estimateCOP(const std::string& mode, const acmodel::InputData& inputdata) override {
        if (callCount_) (*callCount_)++;
        if (history_) history_->push_back(CallRecord{mode, inputdata});
        acmodel::COPResult r;
        r.COP = 4.0;
        r.logMessages.push_back("model evaluation");
        r.power = 0.2; // [kW]
        r.valid = true;
        return r;
    }

    double calculatePowerConsumption(double, double, double) const override { return 0.0; }
    double calculateCoolingCapacity(double, double, double) const override { return 0.0; }
    OperatingTemperatureRange operatingTemperatureRange() const override { return {-1e9, 1e9, -1e9, 1e9}; }
    std::string getModelName() const override { return "FAKE"; }
    nlohmann::json getModelParameters() const override { return nlohmann::json::object(); }

private:
    int* callCount_ = nullptr;
    std::vector<CallRecord>* history_ = nullptr;
};

inline VertexProperties makeNode(const std::string& key, const std::string& type, double t) {
    VertexProperties v{};
    v.key = key;
    v.type = type;
    v.current_t = t;
    v.current_mode = AirconRequestedMode::Cooling;
    v.current_requested_pre_temp = 24.0;
    v.current_pre_temp = 24.0;
    v.on = false;
    return v;
}

inline void setRequestedAndEffective(VertexProperties& v, double t) {
    v.current_requested_pre_temp = t;
    v.current_pre_temp = t;
}

inline nlohmann::json makeAcSpecWithMax(double coolingMaxKw, double heatingMaxKw) {
    return nlohmann::json{
        {"Q",
         {
             {"cooling", {{"max", coolingMaxKw}}},
             {"heating", {{"max", heatingMaxKw}}},
         }},
    };
}

// 外気 OUT・室 IN と、IN から吸い込む空調 A（OFF）・B（ON）。
// FakeAirconModel は B, A の逆順で登録する。
struct TwoAirconFixture {
    ThermalNetwork thermal;
    FlowRateMap flowRates;
    TestController controller;
    int calls = 0;
    std::vector<CallRecord> history;

    TwoAirconFixture() {
        thermal.addNode(makeNode("OUT", "normal", 35.0));
        thermal.addNode(makeNode("IN", "normal", 26.0));
        thermal.addNode(makeNode("A", "aircon", 20.0));
        thermal.addNode(makeNode("B", "aircon", 20.0));
        {
            auto& a = thermal.getNode("A");
            a.outside_node = "OUT";
            a.in_node = "IN";
            a.set_node.clear();
            a.on = false;
        }
        {
            auto& b = thermal.getNode("B");
            b.outside_node = "OUT";
            b.in_node = "IN";
            b.set_node.clear();
            b.on = true;
        }
        {
            auto& out = thermal.getNode("OUT");
            auto& in = thermal.getNode("IN");
            auto& b = thermal.getNode("B");
            out.current_x = 0.018;
            in.current_x = 0.020;
            b.current_x = 0.0;
        }
        // IN -> aircon の流量を入れて、heatCapacity が 0 にならないようにする
        flowRates[{"IN", "A"}] = 0.1;
        flowRates[{"IN", "B"}] = 0.1;
        controller.registerModelForTesting("B", std::make_unique<FakeAirconModel>(&calls, &history));
        controller.registerModelForTesting("A", std::make_unique<FakeAirconModel>(&calls, &history));
    }

    TwoAirconFixture(const TwoAirconFixture&) = delete;
    TwoAirconFixture& operator=(const TwoAirconFixture&) = delete;
};

} // namespace aircon_test
