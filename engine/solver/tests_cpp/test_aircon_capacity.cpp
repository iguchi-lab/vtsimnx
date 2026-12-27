// 空調の能力上限: 設定温度の補正と能力 bracket 探索
#include "aircon_test_support.h"
#include <cstdlib>

using namespace aircon_test;

// Both the coupled duct row and the outer control use the same W limit.
static void checkRatingFallback() {
    VertexProperties node{};
    auto& spec = node.aircon_spec.emplace();
    spec.Q.cooling.rtd = 3.5;
    spec.Q.cooling.mid = 1.8;
    for (double maxKW : {0., -1., std::numeric_limits<double>::infinity()}) {
        spec.Q.cooling.max = maxKW;
        std::string source;
        const auto limit = aircon::capacity::resolveMaxHeatCapacity(node, OperationMode::Cooling, &source);
        const auto duct = aircon::capacity::ductRatings(spec, "cooling");
        expectTrue(limit == 3500. && source == "Q.cooling.rtd" && duct.maximum == *limit,
                   "nonpositive or nonfinite maximum must fall back to rated W in both paths");
    }
    spec.Q.cooling.rtd.reset();
    const auto duct = aircon::capacity::ductRatings(spec, "cooling");
    expectTrue(duct.maximum == 1800. && !duct.validRange(),
               "mid can bound duty but cannot replace rated flow data");
    spec.Q.cooling.mid.reset();
    expectTrue(!aircon::capacity::resolveMaxHeatCapacity(node, OperationMode::Cooling) &&
               aircon::capacity::ductRatings(spec, "cooling").maximum == 0.,
               "no usable equipment ceiling");
}

static void checkCapacityExpansion(OperationMode mode, bool retry) {
    const bool heating = mode == OperationMode::Heating;
    const double set = heating ? 40. : 10.;
    VertexProperties node{};
    node.key = "AC";
    node.in_node = "inlet";
    node.set_node = "remote";
    node.current_pre_temp = set;
    aircon::capacity::CapacityBracketMap brackets;
    if (retry) brackets[node.key] = {set, set, true, true, -1., 2., true};
    std::ostringstream log;
    bool adjusted = false;
    aircon::capacity::applyExceededCapacityAdjustment(node.key, node, mode, heating ? 10. : 40.,
        .1, 500., 900., brackets, log, adjusted);
    const auto& b = brackets.at(node.key);
    expectTrue(adjusted && b.tLow == (heating ? 0. : set) && b.tHigh == (heating ? set : 50.) &&
               node.current_pre_temp == (heating ? 20. : 30.), "expand away from excess in 10, 20, 40 K steps");
    expectTrue(!b.finalVerificationPending && !b.responsePending && b.interpolate == retry,
               "new interval keeps only the interpolation policy");
    if (retry) expectTrue(std::isnan(b.residualLow) && std::isnan(b.residualHigh),
                          "old endpoint residuals cannot seed the next secant");
}

// Control and reporting must evaluate the same duty, including after a
// new flow observation. A silent run still publishes all proposals.
static void checkFleetLoads(int verbosity) {
    TwoAirconFixture fleet;
    fleet.controller.setTestVerbosity(verbosity);
    fleet.thermal.getNode("IN").current_t = 18.;
    for (const char* key : {"A", "B"}) {
        auto& unit = fleet.thermal.getNode(key);
        unit.current_mode = AirconRequestedMode::Heating;
        unit.on = true;
        unit.current_t = 24.;
        unit.ac_spec = makeAcSpecWithMax(4., 4.);
        unit.initializeAirconSpec();
    }
    SimulationConstants constants{};
    VentilationNetwork vent;
    for (double flow : {.1, .2}) {
        fleet.flowRates[{"IN", "A"}] = flow;
        std::ostringstream logs;
        std::vector<AirconStateProposal> proposals;
        const bool changed = fleet.controller.checkAndAdjustCapacity(
            fleet.thermal, vent, constants, fleet.flowRates, logs, nullptr,
            aircon::tol::kSupplyX, &proposals);
        expectTrue(!changed && proposals.size() == 2, "both settled units publish their loads");
        if (proposals.size() != 2) return;
        const auto heat = fleet.controller.collectHeatOutputs(fleet.thermal, fleet.flowRates);
        for (size_t i = 0; i < proposals.size(); ++i) {
            const double volume = i == 0 ? flow : .1;
            const double expected = archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR * volume * 6.;
            expectNear(proposals[i].processedHeatW, expected, 1.e-8, "fresh measured duty per unit");
            expectNear(heat.sensible[i], expected, 1.e-8, "same duty in output");
        }
        const bool logged = logs.str().find("Q.heating.max (physical search target)") != std::string::npos;
        expectTrue(logged == (verbosity > 0), "format diagnostic only when logging is enabled");
    }
}

int main() {
    for (int verbosity : {0, 1, 2}) checkFleetLoads(verbosity);
    checkRatingFallback();
    for (auto mode : {OperationMode::Heating, OperationMode::Cooling}) {
        checkCapacityExpansion(mode, false);
        checkCapacityExpansion(mode, true);
    }
    {
        AirconSpec spec{};
        spec.Q.cooling.rtd = 3.5;
        spec.Q.heating.rtd = 4.;
        spec.Q.heating.max = 6.;
        spec.min_process_heating = .8;
        const auto cool = aircon::capacity::ductRatings(spec, "cooling");
        const auto heat = aircon::capacity::ductRatings(spec, "heating");
        expectTrue(cool.validRange() && cool.maximum == 3500. &&
                   std::abs(cool.minimum - 350.) < 1e-9, "default minimum and rated fallback");
        expectTrue(heat.validRange() && heat.maximum == 6000. && heat.minimum == 800.,
                   "independent heating limits in W");
        using aircon::capacity::runningState;
        expectTrue(runningState(-12., -12.) == AirconControlState::SetpointControlled &&
                   runningState(-11., -12.) == AirconControlState::CapacityLimited,
                   "cooling uses the negative outlet temperature and releases equality");
    }
    // The 5 K midpoint extrapolates to 120 °C for a 12 K lift and
    // 0.6 K room response (15 + 5 * 12.6 / 0.6). Test both sides.
    using aircon::capacity::unsafeCoolingTrial;
    expectTrue(unsafeCoolingTrial(27., 15., 27.59), "short storage step needs a neutral bound");
    expectTrue(!unsafeCoolingTrial(27., 15., 27.61), "safe cooling search stays unchanged");
    expectTrue(!unsafeCoolingTrial(27., 15., 27.), "zero room response is not a bracket");
    expectTrue(!unsafeCoolingTrial(27., 15., 34.), "midpoint still cools");
    expectTrue(!unsafeCoolingTrial(49., 37., 49.2), "setpoint ceiling clips first step");
    TwoAirconFixture fixture;
    auto& thermal = fixture.thermal;
    auto& flowRates = fixture.flowRates;
    auto& controller = fixture.controller;

    {
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        in.current_t = 18.0;
        b.current_t = 24.0;
        b.current_mode = AirconRequestedMode::Heating;
        setRequestedAndEffective(b, 26.0);
        b.on = true;
        b.ac_spec = makeAcSpecWithMax(3.3, 0.5);
        b.initializeAirconSpec();

        VentilationNetwork vent;
        SimulationConstants constants{};
        std::ostringstream logs;
        const bool adjusted = controller.checkAndAdjustCapacity(
            thermal, vent, constants, flowRates, logs);

        expectTrue(adjusted, "heating over-capacity should trigger adjustment");
        expectTrue(b.current_pre_temp < 26.0, "heating setpoint should decrease");
        expectTrue(b.current_pre_temp > 18.0, "heating setpoint should stay above inlet temp");
        expectNear(b.current_requested_pre_temp, 26.0, 1e-12,
                   "requested setpoint must stay at schedule value");
        expectTrue(b.aircon_control_state == AirconControlState::CapacityLimited,
                   "over-capacity should mark CapacityLimited");
    }

    {
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        in.current_t = 30.0;
        b.current_t = 22.0;
        b.current_mode = AirconRequestedMode::Cooling;
        setRequestedAndEffective(b, 24.0);
        b.on = true;
        b.ac_spec = makeAcSpecWithMax(0.5, 5.4);
        b.initializeAirconSpec();

        VentilationNetwork vent;
        SimulationConstants constants{};
        std::ostringstream logs;
        const bool adjusted = controller.checkAndAdjustCapacity(
            thermal, vent, constants, flowRates, logs);

        // The first observation changed the moisture boundary. Capacity must
        // wait for that boundary, even though its transient load is excessive.
        expectTrue(!adjusted, "capacity must wait for the supply boundary");
        expectNear(b.current_pre_temp, 24.0, 1e-12, "transient moisture cannot relax the setpoint");
        bool settledAdjustment = false;
        for (int i = 0; i < 60 && !settledAdjustment; ++i)
            settledAdjustment = controller.checkAndAdjustCapacity(
                thermal, vent, constants, flowRates, logs);
        expectTrue(settledAdjustment, "settled cooling over-capacity should trigger adjustment");
        expectTrue(b.current_pre_temp > 24.0, "cooling setpoint should increase");
        expectTrue(b.current_pre_temp < 30.0, "cooling setpoint should stay below inlet temp");
        expectNear(b.current_requested_pre_temp, 24.0, 1e-12,
                   "cooling requested setpoint must stay at schedule value");
    }

    {
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        in.current_t = 18.0;
        b.current_t = 24.0;
        b.current_mode = AirconRequestedMode::Heating;
        setRequestedAndEffective(b, 26.0);
        b.on = true;
        b.ac_spec = nlohmann::json{
            {"Q", {{"cooling", {{"rtd", 2.2}}}, {"heating", {{"rtd", 2.5}}}}},
        };
        b.initializeAirconSpec();

        VentilationNetwork vent;
        SimulationConstants constants{};
        std::ostringstream logs;
        const bool adjusted = controller.checkAndAdjustCapacity(
            thermal, vent, constants, flowRates, logs);

        expectTrue(!adjusted, "missing Q.max should skip capacity adjustment");
        expectNear(b.current_pre_temp, 26.0, 1e-12, "setpoint unchanged when Q.max is absent");
    }

    // DUCT_CENTRAL: Q.max が無く Q.mid のみの場合も能力上限として扱う（最終フォールバック）
    {
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        in.current_t = 18.0;
        b.current_t = 24.0;
        b.current_mode = AirconRequestedMode::Heating;
        setRequestedAndEffective(b, 26.0);
        b.on = true;
        b.ac_spec = nlohmann::json{
            {"Q", {{"cooling", {{"mid", 2.0}}}, {"heating", {{"mid", 0.5}}}}},  // kW; mid only
        };
        b.initializeAirconSpec();

        VentilationNetwork vent;
        SimulationConstants constants{};
        std::ostringstream logs;
        const bool adjusted = controller.checkAndAdjustCapacity(
            thermal, vent, constants, flowRates, logs);

        expectTrue(adjusted, "Q.mid only (no max/rtd) should still apply capacity limit");
        expectTrue(b.current_pre_temp < 26.0, "heating setpoint should decrease when over mid capacity");
        expectTrue(logs.str().find("Q.heating.mid") != std::string::npos,
                   "source label should indicate mid fallback");
    }

    // DUCT_CENTRAL: max 無し・rtd と mid がある場合は定格 rtd を上限にする（mid ではない）
    {
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        in.current_t = 18.0;
        b.current_t = 24.0;
        b.current_mode = AirconRequestedMode::Heating;
        setRequestedAndEffective(b, 26.0);
        b.on = true;
        // ΔT=6K, V=0.1 → Q≈ρ·cp·V·ΔT ≈ 724 W。mid=0.5kW なら超過、rtd=7.2kW なら余裕。
        b.ac_spec = nlohmann::json{
            {"Q", {{"cooling", {{"mid", 2.0}, {"rtd", 7.2}}},
                   {"heating", {{"mid", 0.5}, {"rtd", 7.2}}}}},
        };
        b.initializeAirconSpec();

        VentilationNetwork vent;
        SimulationConstants constants{};
        std::ostringstream logs;
        const bool adjusted = controller.checkAndAdjustCapacity(
            thermal, vent, constants, flowRates, logs);

        expectTrue(!adjusted, "with rtd>measured, mid must not become capacity cap");
        expectNear(b.current_pre_temp, 26.0, 1e-12, "setpoint unchanged when under Q.rtd");
        expectTrue(logs.str().find("Q.heating.rtd") != std::string::npos,
                   "capacity log should cite Q.heating.rtd");
    }

    // 能力超過で bracket を使った後、処理熱量が不足（0）になったら設定温度を上げて二分探索継続すること
    {
        auto& in = thermal.getNode("IN");
        auto& b = thermal.getNode("B");
        in.current_t = 25.0;
        b.current_t = 30.0;
        b.current_mode = AirconRequestedMode::Heating;
        setRequestedAndEffective(b, 20.0);
        b.on = true;
        b.ac_spec = makeAcSpecWithMax(3.3, 0.5);  // 500W
        b.initializeAirconSpec();

        VentilationNetwork vent;
        SimulationConstants constants{};
        std::ostringstream logs;
        const bool adjusted1 = controller.checkAndAdjustCapacity(
            thermal, vent, constants, flowRates, logs);
        expectTrue(adjusted1, "first call: over capacity should adjust (bracket path when nullopt)");
        const double setpointAfter1 = b.current_pre_temp;

        // 処理熱量が0になるようにする（出口 <= 入口）
        b.current_t = 24.0;
        in.current_t = 25.0;
        const bool adjusted2 = controller.checkAndAdjustCapacity(
            thermal, vent, constants, flowRates, logs);
        expectTrue(adjusted2, "second call: under capacity with bracket should request recalc");
        expectTrue(b.current_pre_temp > setpointAfter1,
                   "under capacity: setpoint should increase toward max capacity");
        // 設定温度が動いたなら必ず recompute 要求（tautology にならないよう明示）
        expectTrue(std::abs(b.current_pre_temp - setpointAfter1) > 1e-9,
                   "under capacity should move effective setpoint");
        expectTrue(adjusted2, "moved setpoint must request recompute");
    }

    // capacityConverged: 現在点が上限近傍なら設定温度を動かさず bracket を終了し、再計算しない
    {
        VertexProperties node;
        node.key = "AC1";
        node.on = true;
        node.current_mode = AirconRequestedMode::Cooling;
        node.current_requested_pre_temp = 24.0;
        node.current_pre_temp = 24.0;
        node.aircon_control_state = AirconControlState::CapacityLimited;

        // 冷房: bracket 幅は大きいが、現在能力は max±tol 内（tol = 500*0.001+1 = 1.5W）
        aircon::capacity::CapacityBracketMap brackets;
        brackets["AC1"] = aircon::capacity::CapacityBracket{24.0, 34.0, false};
        bool adjustmentMade = false;
        std::ostringstream oss;
        // inlet≈setpoint にして公式補正を nullopt にし、bracket 経路へ
        aircon::capacity::applyExceededCapacityAdjustment(
            "AC1",
            node,
            OperationMode::Cooling,
            /*indoorTemp=*/24.0,
            /*airFlowRate=*/0.1,
            /*maxHeatCapacity=*/500.0,
            /*currentTotal=*/500.4,
            brackets,
            oss,
            adjustmentMade);

        expectNear(node.current_pre_temp, 24.0, 1e-12,
                   "capacityConverged must keep current effective setpoint");
        expectTrue(!adjustmentMade,
                   "capacityConverged at current point must not request recompute");
        expectTrue(brackets.find("AC1") == brackets.end(),
                   "capacityConverged should erase bracket");
        expectTrue(node.aircon_control_state == AirconControlState::CapacityLimited,
                   "state stays CapacityLimited");
        expectTrue(oss.str().find("二分探索収束") != std::string::npos,
                   "log should indicate capacity convergence");
    }

    for (const double rating : {500., 2000.}) {
        const double tol=aircon::capacity::capacityResidualToleranceW(rating);
        expectTrue(tol==std::min(0.001, rating*1e-6), "physical capacity residual allowance");
        expectTrue(!aircon::capacity::physicalCapacityExceedsLimit(rating+tol,rating) &&
                   aircon::capacity::physicalCapacityExceedsLimit(rating+1.01*tol,rating),
                   "shared upper edge for duct refresh and final acceptance");
    }

    // A sub-watt excess must trigger an actual network re-solve.
    {
        VertexProperties node;
        node.key = "AC_SMALL_EXCESS";
        node.on = true;
        node.current_pre_temp = 24.0;
        aircon::capacity::CapacityBracketMap brackets;
        brackets[node.key] = {24.0, 34.0, false};
        bool adjusted = false;
        std::ostringstream oss;
        aircon::capacity::applyExceededCapacityAdjustment(
            node.key, node, OperationMode::Cooling, 24.0, 0.1,
            aircon::capacity::boundedSearchTargetW(500.0),
            500.4, brackets, oss, adjusted);
        expectTrue(adjusted, "sub-watt excess must trigger another thermal solve");
        expectTrue(node.current_pre_temp > 24.0, "cooling excess relaxes setpoint");
    }

    // 未収束なら中点へ動かし、bracket は残す（次回も探索継続）
    {
        VertexProperties node;
        node.key = "AC2";
        node.on = true;
        node.current_mode = AirconRequestedMode::Cooling;
        node.current_requested_pre_temp = 24.0;
        node.current_pre_temp = 24.0;
        node.aircon_control_state = AirconControlState::SetpointControlled;

        aircon::capacity::CapacityBracketMap brackets;
        brackets["AC2"] = aircon::capacity::CapacityBracket{24.0, 34.0, false};
        bool adjustmentMade = false;
        std::ostringstream oss;
        aircon::capacity::applyExceededCapacityAdjustment(
            "AC2",
            node,
            OperationMode::Cooling,
            /*indoorTemp=*/24.0,
            /*airFlowRate=*/0.1,
            /*maxHeatCapacity=*/500.0,
            /*currentTotal=*/820.0,  // 明らかに超過 → 中点へ
            brackets,
            oss,
            adjustmentMade);

        expectTrue(adjustmentMade, "over capacity far from max must request recompute");
        expectNear(node.current_pre_temp, 29.0, 1e-9,
                   "cooling over capacity should move to bracket midpoint");
        expectTrue(brackets.find("AC2") != brackets.end(),
                   "non-converged step must keep bracket for next iteration");
        expectNear(brackets["AC2"].tLow, 24.0, 1e-12, "cooling: tLow becomes current");
        expectNear(brackets["AC2"].tHigh, 34.0, 1e-12, "cooling: tHigh unchanged when over");
        expectTrue(!brackets["AC2"].finalVerificationPending,
                   "midpoint step should not arm final verification");
    }

    // bracket 幅だけ収束: 最終検証1回のあと、能力未達でも外側ループを止められること
    {
        VertexProperties node;
        node.key = "AC3";
        node.on = true;
        node.current_mode = AirconRequestedMode::Cooling;
        node.current_requested_pre_temp = 24.0;
        node.current_pre_temp = 24.0;
        node.aircon_control_state = AirconControlState::CapacityLimited;

        // 既に幅が tol 以下の bracket（冷房: 超過側=low, 非超過側=high）
        aircon::capacity::CapacityBracketMap brackets;
        brackets["AC3"] = aircon::capacity::CapacityBracket{24.0000, 24.0005, false};

        bool adjustmentMade = false;
        std::ostringstream oss1;
        aircon::capacity::applyExceededCapacityAdjustment(
            "AC3", node, OperationMode::Cooling, 24.0, 0.1, 500.0,
            /*currentTotal=*/900.0, brackets, oss1, adjustmentMade);

        expectTrue(adjustmentMade, "bracket-width converge should request final verification");
        expectTrue(brackets.find("AC3") != brackets.end(), "bracket kept until final verification");
        expectTrue(brackets["AC3"].finalVerificationPending, "finalVerificationPending armed");
        // 冷房の可行端は tHigh
        expectNear(node.current_pre_temp, 24.0005, 1e-9, "feasible endpoint adopted");

        // 最終検証: 能力誤差はまだ大きいが、pending 消化で終了（拡張不能なら打ち切り）
        adjustmentMade = false;
        std::ostringstream oss2;
        aircon::capacity::applyExceededCapacityAdjustment(
            "AC3", node, OperationMode::Cooling, 24.0, 0.1, 500.0,
            /*currentTotal=*/900.0, brackets, oss2, adjustmentMade);

        // inlet≈setpoint だと推定能力0なので拡張は「可行」と判定されうるが、
        // いずれにせよ最終検証後に無限ループへ入らないこと
        if (brackets.find("AC3") != brackets.end()) {
            // 拡張して継続する場合は再計算要求があり、pending は落ちている
            expectTrue(adjustmentMade, "expanded search should request recompute");
            expectTrue(!brackets["AC3"].finalVerificationPending,
                       "pending cleared after final verification handling");
            // 2回目の最終検証相当をシミュレート: 再び幅収束→pending→検証で終了させる
            brackets["AC3"].tLow = node.current_pre_temp;
            brackets["AC3"].tHigh = node.current_pre_temp + 5e-4;
            brackets["AC3"].finalVerificationPending = false;
            adjustmentMade = false;
            std::ostringstream oss3;
            aircon::capacity::applyExceededCapacityAdjustment(
                "AC3", node, OperationMode::Cooling, 24.0, 0.1, 500.0, 900.0,
                brackets, oss3, adjustmentMade);
            expectTrue(brackets["AC3"].finalVerificationPending, "re-arm pending on width converge");
            adjustmentMade = false;
            // 天井まで拡張済みに見せるため tHigh を天井に固定して拡張失敗→未解決例外
            brackets["AC3"].tLow = 49.999;
            brackets["AC3"].tHigh = 50.0;
            brackets["AC3"].finalVerificationPending = true;
            node.current_pre_temp = 50.0;
            bool threw = false;
            try {
                std::ostringstream oss4;
                aircon::capacity::applyExceededCapacityAdjustment(
                    "AC3", node, OperationMode::Cooling, 24.0, 0.1, 500.0, 900.0,
                    brackets, oss4, adjustmentMade);
            } catch (const simulation::Error& e) {
                threw = true;
                expectTrue(e.code() == simulation::ErrorCode::CapacityConstraintUnresolved,
                           "unresolved capacity should use CapacityConstraintUnresolved");
            }
            expectTrue(threw, "give up after final verify must throw");
            expectTrue(brackets.find("AC3") == brackets.end(),
                       "bracket erased before throw");
        } else {
            expectTrue(!adjustmentMade || oss2.str().find("最終検証") != std::string::npos,
                       "final verification should end or log verification");
        }
    }

    // 最終検証で能力が上限以内なら bracket を消して再計算しない
    {
        VertexProperties node;
        node.key = "AC4";
        node.on = true;
        node.current_pre_temp = 28.0;
        node.aircon_control_state = AirconControlState::CapacityLimited;
        aircon::capacity::CapacityBracketMap brackets;
        brackets["AC4"] = aircon::capacity::CapacityBracket{24.0, 28.0, true};
        bool adjustmentMade = false;
        std::ostringstream oss;
        aircon::capacity::applyExceededCapacityAdjustment(
            "AC4", node, OperationMode::Cooling, 24.0, 0.1, 500.0,
            /*currentTotal=*/499.0, brackets, oss, adjustmentMade);
        expectTrue(brackets.find("AC4") == brackets.end(), "final OK erases bracket");
        expectTrue(!adjustmentMade, "final OK should not request another recompute");
        expectNear(node.current_pre_temp, 28.0, 1e-12, "final OK keeps verified setpoint");
    }

    // 大きな処理熱量を近似入口負荷だけで無視せず、実ネットワークで再評価する
    {
        VertexProperties node;
        node.key = "AC_UNPHYS";
        node.on = true;
        node.current_mode = AirconRequestedMode::Heating;
        node.current_requested_pre_temp = 20.0;
        node.current_pre_temp = 20.0;
        node.aircon_control_state = AirconControlState::SetpointControlled;
        aircon::capacity::CapacityBracketMap brackets;
        bool adjustmentMade = false;
        std::ostringstream oss;
        aircon::capacity::applyExceededCapacityAdjustment(
            "AC_UNPHYS",
            node,
            OperationMode::Heating,
            /*indoorTemp=*/18.84,
            /*airFlowRate=*/0.05,
            /*maxHeatCapacity=*/7734.0,
            /*currentTotal=*/61198.1,
            brackets,
            oss,
            adjustmentMade);
        expectTrue(adjustmentMade, "exceeded measured capacity must request recompute");
        expectTrue(node.current_pre_temp < 20.0, "capacity search lowers heating target");
        expectTrue(!brackets.empty(), "inlet approximation cannot bypass capacity search");
    }

    // 入口・設定・風量からも超過するときは、従来どおり設定探索する
    {
        VertexProperties node;
        node.key = "AC_REAL";
        node.on = true;
        node.current_mode = AirconRequestedMode::Heating;
        node.current_requested_pre_temp = 20.0;
        node.current_pre_temp = 20.0;
        node.aircon_control_state = AirconControlState::SetpointControlled;
        aircon::capacity::CapacityBracketMap brackets;
        bool adjustmentMade = false;
        std::ostringstream oss;
        aircon::capacity::applyExceededCapacityAdjustment(
            "AC_REAL",
            node,
            OperationMode::Heating,
            /*indoorTemp=*/0.0,
            /*airFlowRate=*/0.5,
            /*maxHeatCapacity=*/5000.0,
            /*currentTotal=*/12000.0,
            brackets,
            oss,
            adjustmentMade);
        expectTrue(adjustmentMade, "physical over-capacity still searches setpoint");
        expectTrue(node.current_pre_temp < 20.0,
                   "physical over-capacity lowers heating setpoint");
    }

    // A remote duct coil must use its air-side enthalpy difference even
    // when the sequential solver disables the active duct constraints.
    {
        const char* previous = std::getenv("VTSIMNX_BETA_COUPLING");
        const std::string previousValue = previous ? previous : "";
        const bool hadPrevious = previous != nullptr;
        for (const char* solver : {"auto", "0"}) {
            if (std::string(solver) == "auto") unsetenv("VTSIMNX_BETA_COUPLING");
            else setenv("VTSIMNX_BETA_COUPLING", solver, 1);
            for (const bool heating : {false, true}) {
                TwoAirconFixture duct;
                duct.thermal.addNode(makeNode("SET", "normal", 24.0));
                auto& in = duct.thermal.getNode("IN");
                auto& unit = duct.thermal.getNode("B");
                in.current_t = 27.55664253;
                in.current_x = 0.01699649356;
                unit.current_t = heating ? 40.0 : 14.63604641;
                unit.current_x = heating ? in.current_x :
                    std::min(in.current_x, archenv::absolute_humidity(unit.current_t, 95.0));
                unit.model = "DUCT_CENTRAL";
                unit.set_node = "SET";
                unit.control_mode = AirconControlMode::TemperaturePriority;
                unit.current_mode = heating ? AirconRequestedMode::Heating : AirconRequestedMode::Cooling;
                unit.ac_spec = makeAcSpecWithMax(100.0, 100.0);
                unit.ac_spec["latent_method"] = "rh95";
                unit.initializeAirconSpec();
                duct.flowRates[{"IN", "B"}] = 0.2;
                SimulationConstants constants{};
                constants.temperatureCalc = true;
                constants.humidityCalc = true;
                constants.moistEnthalpyEnabled = false;
                VentilationNetwork vent;
                std::ostringstream logs;
                duct.controller.checkAndAdjustCapacity(
                    duct.thermal, vent, constants, duct.flowRates, logs);
                expectTrue(unit.aircon_step.rac_enthalpy_load,
                           "duct coil enthalpy must not depend on solver choice");
                const auto heat = duct.controller.collectHeatOutputs(duct.thermal, duct.flowRates);
                const double expected = archenv::DENSITY_DRY_AIR * 0.2 *
                    std::abs(archenv::total_enthalpy_from_x(unit.current_t, unit.current_x) -
                             archenv::total_enthalpy_from_x(in.current_t, in.current_x));
                expectNear(heat.sensible.at(1) + heat.latent.at(1), expected, 1e-6,
                           "reported duct coil duty equals the air-side enthalpy difference");
                if (heating) {
                    unit.ac_spec = makeAcSpecWithMax(100., expected / 1000.);
                    unit.initializeAirconSpec();
                    unit.aircon_control_state = AirconControlState::CapacityLimited;
                    unit.current_requested_pre_temp = 24.;
                    unit.current_pre_temp = 22.;
                    bool refresh = false;
                    std::vector<AirconStateProposal> proposals;
                    std::ostringstream settled;
                    const auto check = [&] {
                        return duct.controller.checkAndAdjustCapacity(
                            duct.thermal, vent, constants, duct.flowRates, settled, &refresh,
                            aircon::tol::kSupplyX, &proposals, true);
                    };
                    expectTrue(!check() && !refresh && !proposals.empty() &&
                               proposals.back().hasMaxCapacity && unit.current_pre_temp == 22. &&
                               settled.str().find("最大処理熱量=") == std::string::npos,
                               "settled duct row bypasses room search and retains diagnostics");
                    unit.current_t += 0.1;
                    expectTrue(!check() && refresh, "changed full duty requests a fresh duct solve");
                }
            }
        }
        if (hadPrevious) setenv("VTSIMNX_BETA_COUPLING", previousValue.c_str(), 1);
        else unsetenv("VTSIMNX_BETA_COUPLING");
    }

    return finish();
}
