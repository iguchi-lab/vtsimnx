// 空調の電力・COP と処理熱量
#include "aircon_test_support.h"

using namespace aircon_test;

int main() {
    TwoAirconFixture fixture;
    auto& thermal = fixture.thermal;
    auto& flowRates = fixture.flowRates;
    auto& controller = fixture.controller;
    auto& calls = fixture.calls;
    auto& history = fixture.history;

    // OFF(A) は 0.0、ON(B) は estimateCOP が呼ばれて値が入る
    {
        calls = 0;
        history.clear();
        auto powerW = controller.calculatePowerValues(thermal, flowRates, std::cout);
        expectTrue(powerW.size() == 2, "power size");
        if (powerW.size() == 2) {
            expectNear(powerW[0], 0.0, 0.0, "A power=0 when off");
            expectNear(powerW[1], 200.0, 1e-9, "B power=0.2kW -> 200W");
        }
        expectTrue(calls == 1, "estimateCOP called only for ON aircon (power)");
        expectTrue(!history.empty(), "history has one entry");
        if (!history.empty()) {
            const auto& in = history.back().input;
            expectNear(in.V_inner, 0.1, 1e-12,
                       "COP receives the exact process flow from the ventilation network");
            expectTrue(in.Q_L > 0.0, "Q_L should be positive in humid cooling case");
            expectNear(in.Q, in.Q_S + in.Q_L, 1e-6, "Q should equal Q_S + Q_L");
        }
    }
    // 潜熱4方式目(coil_aoaf): 計算が有効になり、Af/Ao を変えると Q_L が変化すること
    {
        auto& b = thermal.getNode("B");
        b.on = true;
        b.current_mode = AirconRequestedMode::Cooling;
        b.current_t = 20.0;
        thermal.getNode("IN").current_x = 0.014;
        b.ac_spec = nlohmann::json{
            {"latent_method", "coil_aoaf"},
            {"Af", 0.133},
            {"Ao", 2.42},
        };

        calls = 0;
        history.clear();
        (void)controller.calculatePowerValues(thermal, flowRates, std::cout);
        expectTrue(calls == 1, "coil_aoaf: estimateCOP should be called for ON aircon");
        expectTrue(!history.empty(), "coil_aoaf: history should have one entry");
        double qlDefault = 0.0;
        if (!history.empty()) {
            qlDefault = history.back().input.Q_L;
            expectTrue(qlDefault >= 0.0, "coil_aoaf: Q_L should be non-negative");
            expectNear(history.back().input.V_inner, .1, 1e-12,
                       "coil COP uses actual network airflow");
        }

        // 飽和制約が支配しない条件ではコイル面積が除湿量に反映される
        b.ac_spec = nlohmann::json{
            {"latent_method", "coil_aoaf"},
            {"Af", 0.133},
            {"Ao", 4.84},
        };
        calls = 0;
        history.clear();
        (void)controller.calculatePowerValues(thermal, flowRates, std::cout);
        expectTrue(calls == 1, "coil_aoaf(Ao=4.84): estimateCOP should be called");
        expectTrue(!history.empty(), "coil_aoaf(Ao=4.84): history should have one entry");
        if (!history.empty()) {
            const double qlLargeAo = history.back().input.Q_L;
            expectTrue(qlLargeAo >= 0.0, "coil_aoaf: Q_L should stay non-negative when Ao changes");
            expectTrue(std::abs(qlLargeAo - qlDefault) > 1e-9,
                       "coil_aoaf: Q_L should change when Ao changes");
        }
    }
    {
        calls = 0;
        history.clear();
        auto cop = controller.calculateCOPValues(thermal, flowRates, std::cout);
        expectTrue(cop.size() == 2, "cop size");
        if (cop.size() == 2) {
            expectNear(cop[0], 0.0, 0.0, "A COP=0 when off");
            expectNear(cop[1], 4.0, 1e-12, "B COP=4.0");
        }
        expectTrue(calls == 1, "estimateCOP called only for ON aircon (cop)");
    }

    // ON でも処理熱量 0 なら COP 推定を呼ばず電力・COP=0（エラーにしない）
    {
        FlowRateMap zeroFlow;
        zeroFlow[{"IN", "A"}] = 0.0;
        zeroFlow[{"IN", "B"}] = 0.0;
        calls = 0;
        history.clear();
        auto powerW = controller.calculatePowerValues(thermal, zeroFlow, std::cout);
        auto cop = controller.calculateCOPValues(thermal, zeroFlow, std::cout);
        expectTrue(powerW.size() == 2 && cop.size() == 2, "zero-load power/cop size");
        if (powerW.size() == 2 && cop.size() == 2) {
            expectNear(powerW[0], 0.0, 0.0, "A power=0 (off)");
            expectNear(powerW[1], 0.0, 0.0, "B power=0 when load=0");
            expectNear(cop[0], 0.0, 0.0, "A COP=0 (off)");
            expectNear(cop[1], 0.0, 0.0, "B COP=0 when load=0");
        }
        expectTrue(calls == 0, "estimateCOP not called when load=0");
        expectTrue(history.empty(), "history empty when load=0");
    }

    // sensibleHeatCapacity も OFF は 0、ON のみ正値になること
    {
        auto sensible = controller.collectAirconDataValues(thermal, flowRates, "sensibleHeatCapacity");
        expectTrue(sensible.size() == 2, "sensible heat size");
        if (sensible.size() == 2) {
            expectNear(sensible[0], 0.0, 0.0, "A sensible heat=0 when off");
            expectTrue(sensible[1] > 0.0, "B sensible heat > 0 when on");
        }
    }

    // 出力収集は current_x を変更しない
    {
        auto& b = thermal.getNode("B");
        b.on = true;
        b.current_mode = AirconRequestedMode::Cooling;
        b.current_t = 14.0;
        b.current_x = 0.011111;
        b.ac_spec = nlohmann::json{{"latent_method", "rh95"}};
        thermal.getNode("IN").current_x = 0.020;
        thermal.getNode("IN").current_t = 27.0;
        const double xBefore = b.current_x;
        (void)controller.collectAirconDataValues(thermal, flowRates, "sensibleHeatCapacity");
        (void)controller.collectAirconDataValues(thermal, flowRates, "latentHeatCapacity");
        expectNear(b.current_x, xBefore, 0.0, "collectAirconDataValues must not mutate current_x");
    }

    // 処理熱量: 暖房で出口<=入口なら0、冷房で入口<=出口なら0
    {
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        in.current_t = 26.0;
        b.current_t = 20.0;  // 出口 < 入口
        b.on = true;
        const double heatH = controller.calculateHeatCapacity(thermal, "heating", "IN", "B", flowRates);
        expectNear(heatH, 0.0, 1e-9, "heating: outlet < inlet => heat 0");
        in.current_t = 20.0;
        b.current_t = 26.0;  // 入口 < 出口
        const double heatC = controller.calculateHeatCapacity(thermal, "cooling", "IN", "B", flowRates);
        expectNear(heatC, 0.0, 1e-9, "cooling: inlet < outlet => heat 0");
    }

    // AUTOモード: 室内温と吹出温の関係で operationMode が cooling/heating に分岐すること
    {
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        b.on = true;
        b.current_mode = AirconRequestedMode::Auto;
        b.in_node = "IN";

        // indoor > airconTemp -> cooling
        in.current_t = 27.0;
        b.current_t = 20.0;
        calls = 0;
        history.clear();
        (void)controller.calculatePowerValues(thermal, flowRates, std::cout);
        expectTrue(calls == 1, "AUTO mode (cooling path): estimateCOP called");
        expectTrue(!history.empty() && history.back().mode == "cooling",
                   "AUTO mode (cooling path): mode should be cooling");

        // indoor <= airconTemp -> heating
        in.current_t = 20.0;
        b.current_t = 24.0;
        calls = 0;
        history.clear();
        (void)controller.calculatePowerValues(thermal, flowRates, std::cout);
        expectTrue(calls == 1, "AUTO mode (heating path): estimateCOP called");
        expectTrue(!history.empty() && history.back().mode == "heating",
                   "AUTO mode (heating path): mode should be heating");
    }

    // 異常系: in_node が不正なら例外を握りつぶして電力0で継続すること
    {
        // A は正しい入力で冷房運転している比較対象
        auto& a = thermal.getNode("A");
        a.on = true;
        a.current_mode = AirconRequestedMode::Cooling;
        a.current_t = 20.0;
        thermal.getNode("IN").current_t = 27.0;
        auto& b = thermal.getNode("B");
        b.on = true;
        b.current_mode = AirconRequestedMode::Cooling;
        b.in_node = "NO_SUCH_NODE";

        calls = 0;
        history.clear();
        bool powerFailed = false;
        try {
            (void)controller.calculatePowerValues(thermal, flowRates, std::cout);
        } catch (const simulation::Error& error) {
            powerFailed = error.code() == simulation::ErrorCode::AirconPowerFailed;
        }
        expectTrue(powerFailed, "invalid power input must fail instead of producing valid zero power");
        expectTrue(calls == 1, "invalid in_node case: only valid unit should call estimateCOP");
    }

    // 符号付き処理熱量ヘルパ
    {
        const double qHeat = thermal_moist_air::signedProcessedHeatW(
            20.0, 0.0, 30.0, 0.0, 0.1, /*moist=*/false);
        const double qCool = thermal_moist_air::signedProcessedHeatW(
            26.0, 0.0, 16.0, 0.0, 0.1, /*moist=*/false);
        expectTrue(qHeat > 0.0, "heating deltaT → positive signed heat");
        expectTrue(qCool < 0.0, "cooling deltaT → negative signed heat");
        FlowRateMap fr;
        fr[{"IN", "B"}] = 0.1;
        thermal.getNode("IN").current_t = 20.0;
        thermal.getNode("B").current_t = 30.0;
        const double qCtrl = controller.calculateSignedProcessedHeat(thermal, "IN", "B", fr);
        expectNear(qCtrl, qHeat, 1e-6, "controller signed heat matches helper");
    }

    return finish();
}
