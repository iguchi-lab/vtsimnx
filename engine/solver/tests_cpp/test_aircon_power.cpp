#include <array>
// 空調の電力・COP と処理熱量
#include "aircon_test_support.h"
#include <cstdlib>
#include <sstream>
#include "acmodel/duct_central_model.h"

using namespace aircon_test;

int main() {
    {
        TwoAirconFixture sample;
        auto& net = sample.thermal;
        auto read = [&]() { return sample.controller.collectRoomOutputs(net).relativeHumidity; };
        net.getNode("A").set_node = "IN";
        net.getNode("B").set_node = "OUT";
        const auto before = read();
        expectTrue(before[0] != before[1], "distinct room references");
        net.getNode("A").set_node = "OUT";
        expectTrue(read()[0] == before[1], "changed room without rebuilding");
        const auto in = net.getNode("IN");
        const auto out = net.getNode("OUT");
        std::ostringstream logs;
        net.buildFromData({}, {}, {}, SimulationConstants{}, logs);
        net.addNode(makeNode("B", "aircon", 20.0));
        net.addNode(out);
        net.addNode(in);
        bool missing = false;
        try {
            (void)read();
        } catch (const std::out_of_range&) {
            missing = true;
        }
        expectTrue(missing, "missing equipment still throws after rebuild");
        net.addNode(makeNode("A", "aircon", 20.0));
        net.getNode("A").set_node = "IN";
        net.getNode("B").set_node = "OUT";
        expectTrue(read() == before, "rebuild preserves sorted unit order and refreshes rooms");
    }
    // 確定した室・機器の状態から出力を取得し、運転要求や水分状態を変更しない。
    {
        TwoAirconFixture sample;
        auto& unit = sample.thermal.getNode("B");
        auto& room = sample.thermal.getNode("IN");
        unit.set_node = "IN";
        unit.control_mode = AirconControlMode::IdealRoomLoad;
        unit.current_mode = AirconRequestedMode::Cooling;
        unit.current_requested_pre_temp = 24.0;
        unit.current_pre_rh = 50.0;
        unit.required_heat_w = -540.0;
        unit.aircon_step.required_latent_w = 120.0;
        const double x = room.current_x;
        auto read = [&](const char* key) {
            return sample.controller.collectAirconDataValues(sample.thermal, sample.flowRates, key).at(1);
        };
        expectNear(read("sensibleHeatCapacity"), 540., 0., "cooling sensible magnitude");
        expectNear(read("latentHeatCapacity"), 120., 0., "positive latent load");
        expectNear(read("reheatCapacity"), 0., 0., "no ideal reheat");
        expectNear(read("temperatureUnmet"), 2., 0., "cooling above set point");
        const double rh = read("roomRelativeHumidity");
        expectTrue(rh > 50., "fixture exceeds humidity target");
        expectNear(read("humidityUnmet"), rh - 50., 0., "cooling humidity excess");
        expectTrue(room.current_x == x && unit.required_heat_w == -540. &&
                   unit.aircon_step.required_latent_w == 120., "read leaves loads and humidity unchanged");
        unit.current_mode = AirconRequestedMode::Heating;
        unit.aircon_step.required_latent_w = -1.;
        unit.current_requested_pre_temp = 29.;
        expectNear(read("sensibleHeatCapacity"), 0., 0., "opposite load");
        expectNear(read("latentHeatCapacity"), 0., 0., "no negative ideal latent");
        expectNear(read("humidityUnmet"), 0., 0., "no heating humidity excess");
        expectNear(read("temperatureUnmet"), 3., 0., "heating below set point");
        unit.current_mode = AirconRequestedMode::Auto;
        expectNear(read("temperatureUnmet"), 3., 0., "auto absolute difference");
        expectNear(read("sensibleHeatCapacity"), 540., 0., "auto magnitude");
        unit.required_heat_w = std::numeric_limits<double>::quiet_NaN();
        expectNear(read("sensibleHeatCapacity"), 0., 0., "missing ideal demand");
        unit.on = false;
        unit.required_heat_w = 500.;
        expectNear(read("sensibleHeatCapacity"), 0., 0., "stopped despite demand");
        expectNear(read("temperatureUnmet"), 3., 0., "room reporting continues when off");
    }
    // #422: v2.3.0 の出力互換性。欠損と正常なゼロの区別は別変更で扱う。
    {
        TwoAirconFixture sample;
        auto& network = sample.thermal;
        auto read = [&](const char* key) {
            return sample.controller.collectAirconDataValues(network, sample.flowRates, key);
        };
        network.getNode("B").current_t = 18.0;
        expectTrue(read("airconTemp") == std::vector<double>{20.0, 18.0}, "sorted outlet temperatures");
        expectTrue(read("inTemp") == std::vector<double>{26.0, 26.0}, "shared inlet");
        expectTrue(!sample.controller.tryCollectAirconDataValues(network, sample.flowRates, "unknown"),
                   "unknown is distinct from a real zero");
        const auto known = sample.controller.tryCollectAirconDataValues(network, sample.flowRates, "reheatCapacity");
        expectTrue(known && known->at(0) == 0., "stopped unit has a known zero");
        expectTrue(read("unknown") == std::vector<double>{0.0, 0.0}, "legacy unknown output");

        auto& a = network.getNode("A");
        a.in_node.clear();
        expectTrue(read("inTemp") == std::vector<double>{0.0, 26.0}, "missing inlet is local to A");
        a.set_node = "missing-room";
        network.getNode("B").set_node = "IN";
        bool missing = false;
        try {
            (void)network.getNode(a.set_node);
        } catch (const std::exception&) {
            missing = true;
        }
        expectTrue(missing, "invalid room must exercise throwing lookup");
        std::ostringstream diagnostics;
        const auto rh = sample.controller.collectRoomOutputs(network, {&diagnostics, 37}).relativeHumidity;
        expectTrue(rh == read("roomRelativeHumidity"), "diagnostics preserve values");
        const auto warning = diagnostics.str();
        expectTrue(warning == "[WARN] aircon_output_fallback step_index=37 unit=A "
                              "fields=roomRelativeHumidity,humidityUnmet,temperatureUnmet\n",
                   "trace only the affected unit and columns");
        expectTrue(rh.size() == 2 && rh[0] == 0.0 && rh[1] > 0.0,
                   "room lookup failure must not suppress the next unit");
        a.set_node = "IN";
        sample.controller.collectRoomOutputs(network, {&diagnostics, 38});
        sample.controller.collectHeatOutputs(network, sample.flowRates, {&diagnostics, 38});
        expectTrue(diagnostics.str() == warning, "no warning for valid zeros or recovered rooms");
        expectTrue(read("roomRelativeHumidity").at(0) > 0.0, "recovered room is read again");
    }


    TwoAirconFixture fixture;
    auto& thermal = fixture.thermal;
    auto& flowRates = fixture.flowRates;
    auto& controller = fixture.controller;
    auto& calls = fixture.calls;
    auto& history = fixture.history;

    // 通常の時系列出力では確定した運転点を一度だけ評価する。
    {
        std::ostringstream together, separate;
        const auto result = controller.collectPowerOutputs(thermal, flowRates, together);
        expectTrue(calls == 1, "one evaluation for both power and COP");
        const auto watts = controller.calculatePowerValues(thermal, flowRates, separate);
        const auto cop = controller.calculateCOPValues(thermal, flowRates, separate);
        expectTrue(result.powerW == watts && result.cop == cop, "same power and COP including off units");
        expectTrue(together.str() == separate.str(), "unchanged output log");
        expectTrue(calls == 3, "individual queries evaluate the current state");
        FlowRateMap noFlow;
        noFlow[{"IN", "A"}] = noFlow[{"IN", "B"}] = 0.;
        const auto next = controller.collectPowerOutputs(thermal, noFlow, together);
        expectTrue(next.powerW.at(1) == 0. && next.cop.at(1) == 0., "no stale result between calls");
    }

    {
        TwoAirconFixture verbose;
        verbose.controller.setTestVerbosity(2);
        std::ostringstream together, separate;
        const auto out = verbose.controller.collectPowerOutputs(verbose.thermal, verbose.flowRates, together);
        expectTrue(verbose.calls == 2, "verbose mode keeps both model evaluations");
        const auto power = verbose.controller.calculatePowerValues(verbose.thermal, verbose.flowRates, separate);
        const auto cop = verbose.controller.calculateCOPValues(verbose.thermal, verbose.flowRates, separate);
        expectTrue(out.powerW == power && out.cop == cop, "verbose output values");
        expectTrue(together.str().find("model evaluation") != std::string::npos &&
                   together.str() == separate.str(), "preserve verbose model log order");
    }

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

    // #759: power output alone uses a marked rated-COP estimate for
    // the two invalid low-outdoor-temperature source-model points.
    {
        TwoAirconFixture sample;
        auto& net = sample.thermal;
        auto& unit = net.getNode("B");
        unit.model = "RAC";
        unit.current_mode = AirconRequestedMode::Cooling;
        unit.ac_spec = {
            {"Q", {{"cooling", {{"rtd", 5.6}, {"max", 5.94462}}},
                   {"heating", {{"rtd", 6.68530}, {"max", 10.04705}}}}},
            {"P", {{"cooling", {{"rtd", 1.7266896891958559}}},
                   {"heating", {{"rtd", 1.6080869795299833}}}}},
            {"dualcompressor", false}
        };
        sample.controller.registerModelForTesting("B",
            acmodel::AirconModelFactory::createModel("RAC", unit.ac_spec));
        auto& in = net.getNode("IN");
        auto& out = net.getNode("OUT");
        in.current_t = 27.; in.current_x = .006;
        out.current_x = .004; unit.current_x = in.current_x;
        constexpr double flow = .277778;
        sample.flowRates[{"IN", "B"}] = flow;
        const double ratedCOP = 5.6 / 1.7266896891958559;
        for (const auto& point : {std::array<double, 2>{7.9, 475.025725},
                                  std::array<double, 2>{8.4, 562.186001}}) {
            out.current_t = point[0];
            unit.current_t = in.current_t -
                point[1] / (archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR * flow);
            std::ostringstream warnings;
            const auto result = sample.controller.collectPowerOutputs(net, sample.flowRates, warnings);
            expectNear(result.powerW[1], point[1] / ratedCOP, 1e-6, "invalid RAC point uses rated COP");
            expectNear(result.cop[1], ratedCOP, 1e-12, "marked estimated COP");
            expectNear(result.ratedCopEstimateW[1], result.powerW[1], 1e-12, "estimated power is reported");
            expectTrue(result.ratedCopEstimateW[0] == 0., "other unit is not reported as estimated");
            expectTrue(warnings.str().find("rac_cooling_power_rated_cop_estimate unit=B") != std::string::npos,
                       "fallback is explicitly logged including at verbosity zero");
            out.current_t = 35.;
            std::ostringstream normalLog;
            const auto regular = sample.controller.collectPowerOutputs(net, sample.flowRates, normalLog);
            expectTrue(regular.ratedCopEstimateW[1] == 0., "ordinary cooling is not reported as estimated");
            expectTrue(regular.powerW[1] > 0. && normalLog.str().find("rated_cop_estimate") == std::string::npos,
                       "ordinary cooling never uses estimate");
        }
        // The pre-existing temperature domain guard is not bypassed.
        out.current_t = -25.;
        bool failed = false;
        try {
            std::ostringstream logs;
            (void)sample.controller.collectPowerOutputs(net, sample.flowRates, logs);
        } catch (const simulation::Error& e) {
            failed = e.code() == simulation::ErrorCode::AirconPowerFailed;
        }
        expectTrue(failed, "RAC out-of-range temperature remains an error");
    }

    // 異常系: in_node が不正なら電力評価エラーとして停止すること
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
        expectTrue(calls == 1, "invalid in_node case: only valid unit should call estimateCOP");
        bool batchFailed = false;
        try {
            (void)controller.collectPowerOutputs(thermal, flowRates, std::cout);
        } catch (const simulation::Error& error) {
            batchFailed = error.code() == simulation::ErrorCode::AirconPowerFailed;
        }
        expectTrue(batchFailed && calls == 2, "batch reports invalid inlet after the valid unit");
        expectTrue(powerFailed, "invalid power input must fail instead of producing valid zero power");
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


    // #342: actual DUCT_CENTRAL power model, with a separate return and controlled room.
    // Test the power boundary independently of the thermal iteration or fan control.
    {
        TwoAirconFixture duct;
        auto& network = duct.thermal;
        network.addNode(makeNode("ROOM", "normal", 27.0));
        auto& unit = network.getNode("B");
        auto& inlet = network.getNode("IN");
        auto& outside = network.getNode("OUT");
        unit.model = "DUCT_CENTRAL";
        unit.set_node = "ROOM";
        unit.current_mode = AirconRequestedMode::Cooling;
        unit.current_requested_pre_temp = 27.0;
        unit.current_pre_temp = 27.0;
        unit.current_t = 23.0;
        unit.vol_zero = 0.0;
        inlet.current_x = outside.current_x = unit.current_x = 0.005;
        duct.flowRates[{"IN", "B"}] = 0.3;
        unit.ac_spec = nlohmann::json{
            {"Q", {{"cooling", {{"min", 2.682626}, {"mid", 3.832323}, {"rtd", 7.664646}}},
                   {"heating", {{"min", 2.706897}, {"mid", 3.866996}, {"rtd", 7.733992}}}}},
            {"P", {{"cooling", {{"rtd", 2.417870}}}, {"heating", {{"rtd", 2.056912}}}}},
            {"P_fan", {{"cooling", {{"mid", 0.188513}, {"rtd", 0.240326}}},
                       {"heating", {{"mid", 0.188981}, {"rtd", 0.241263}}}}},
            {"V_inner", {{"cooling", {{"mid", 0.349611}, {"dsgn", 0.361468}, {"rtd", 0.457554}}},
                         {"heating", {{"mid", 0.350587}, {"dsgn", 0.363011}, {"rtd", 0.459508}}}}},
            {"latent_method", "none"},
        };
        duct.controller.registerModelForTesting("B",
            std::make_unique<acmodel::DuctCentralModel>(unit.ac_spec));

        const auto expectValid = [&] {
            auto power = duct.controller.calculatePowerValues(network, duct.flowRates, std::cout);
            auto cop = duct.controller.calculateCOPValues(network, duct.flowRates, std::cout);
            expectTrue(power.size() == 2 && std::isfinite(power.at(1)) && power.at(1) > 0.0,
                       "DUCT_CENTRAL valid boundary has positive power");
            expectTrue(cop.size() == 2 && std::isfinite(cop.at(1)) && cop.at(1) > 0.0,
                       "DUCT_CENTRAL valid boundary has positive COP");
        };
        const auto expectDomainError = [&](const std::string& temperature) {
            for (bool power : {true, false}) {
                bool rejected = false;
                try {
                    if (power) (void)duct.controller.calculatePowerValues(network, duct.flowRates, std::cout);
                    else (void)duct.controller.calculateCOPValues(network, duct.flowRates, std::cout);
                } catch (const simulation::Error& e) {
                    const std::string msg = e.what();
                    rejected = e.code() == simulation::ErrorCode::AirconPowerFailed;
                    for (const std::string field : {"Aircon power evaluation failed: B", "model=DUCT_CENTRAL",
                            "mode=cooling", "in_node=IN", "outside_node=OUT", "適用温度範囲外"}) {
                        expectTrue(msg.find(field) != std::string::npos, "power domain diagnostic: " + field);
                    }
                    expectTrue(msg.find(temperature) != std::string::npos, "actual temperature: " + temperature);
                }
                expectTrue(rejected, "positive load outside domain must fail instead of reporting zero");
            }
        };

        const char* maxInlet = "VTSIMNX_DUCT_COOLING_EXTRAPOLATION_MAX_C";
        const char* prior = std::getenv(maxInlet);
        const std::string saved = prior ? prior : "";
        unsetenv(maxInlet);
        outside.current_t = 32.0;
        inlet.current_t = 35.0;
        expectValid();
        inlet.current_t = 35.001;
        expectDomainError("室内側温度=35.001000");
        inlet.current_t = 40.3;
        expectDomainError("室内側温度=40.300000");
        for (const char* invalid : {"40", "41C", "inf", "nan", ""}) {
            setenv(maxInlet, invalid, 1);
            expectDomainError("室内側温度=40.300000");
        }
        setenv(maxInlet, "40.3", 1);
        std::ostringstream warnings;
        const auto trial = duct.controller.collectPowerOutputs(network, duct.flowRates, warnings);
        expectTrue(std::isfinite(trial.powerW.at(1)) && trial.powerW.at(1) > 0. &&
                   std::isfinite(trial.cop.at(1)) && trial.cop.at(1) > 0., "finite extrapolated power and COP");
        const auto warning = warnings.str();
        expectTrue(warning.find("duct_cooling_power_extrapolated") != std::string::npos &&
                   warning.find("40.300000") != std::string::npos, "log the actual hot inlet");
        expectNear(inlet.current_t, 40.3, 0., "do not clip the return air");
        inlet.current_t = 40.301;
        expectDomainError("室内側温度=40.301000");
        inlet.current_t = 39.;
        outside.current_t = 50.001;
        expectDomainError("外気温度=50.001000");
        if (prior) setenv(maxInlet, saved.c_str(), 1);
        else unsetenv(maxInlet);
        inlet.current_t = 30.0;
        outside.current_t = 50.0;
        expectValid();
        outside.current_t = 50.001;
        expectDomainError("外気温度=50.001000");

        // High temperature is not itself an invalid thermal state. No
        // compressor operation: passive flow is free; intentional flow
        // consumes only fan power even outside the compressor model domain.
        inlet.current_t = 40.3;
        unit.current_t = inlet.current_t;
        unit.on = false;
        auto power = duct.controller.calculatePowerValues(network, duct.flowRates, std::cout);
        auto cop = duct.controller.calculateCOPValues(network, duct.flowRates, std::cout);
        expectNear(power.at(1), 0.0, 0.0, "stopped duct, passive flow");
        expectNear(cop.at(1), 0.0, 0.0, "stopped duct COP");
        unit.on = true;
        power = duct.controller.calculatePowerValues(network, duct.flowRates, std::cout);
        cop = duct.controller.calculateCOPValues(network, duct.flowRates, std::cout);
        const double expectedFanW = 1000.0 * 0.240326 * 0.3 / 0.361468;
        expectNear(power.at(1), expectedFanW, 1e-8, "duct fan-only power outside compressor domain");
        expectNear(cop.at(1), 0.0, 0.0, "duct fan-only COP");

        unit.on = false;
        unit.aircon_step.duct_fan_only_m3s = 0.3;
        const auto commanded = duct.controller.collectPowerOutputs(network, duct.flowRates, std::cout);
        expectNear(commanded.powerW.at(1), expectedFanW, 1e-8, "fan-only command with compressor off");
        expectNear(commanded.cop.at(1), 0.0, 0.0, "fan-only command COP");
        unit.aircon_step.duct_fan_only_m3s = 0.0;
        unit.vol_zero = 0.3;
        const auto ventilation = duct.controller.collectPowerOutputs(network, duct.flowRates, std::cout);
        expectNear(ventilation.powerW.at(1), expectedFanW, 1e-8, "ventilation with compressor off");
    }

    return finish();
}
