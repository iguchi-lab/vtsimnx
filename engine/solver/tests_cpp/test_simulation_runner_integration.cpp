#include <iostream>
#include "output/output_selection.h"
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "aircon/aircon_controller.h"
#include "network/contaminant_network.h"
#include "network/humidity_network.h"
#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "simulation_aircon_iteration.h"
#include "simulation_error.h"
#include "simulation_inner_state.h"
#include "simulation_runner.h"
#include "simulation_runtime_state.h"
#include "types/common_types.h"
#include "vtsim_solver.h"
#include "vtsimnx_solver_timing.h"

namespace {

int g_failures = 0;

void fail(const std::string& msg) {
    ++g_failures;
    std::cerr << "[FAIL] " << msg << "\n";
}

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) fail(msg);
}

std::optional<simulation::AirconIterationAction> alwaysRecomputeForCapacity(simulation::AirconIterationContext&) {
    return simulation::AirconIterationAction::RecomputeForCapacity;
}

std::optional<simulation::AirconIterationAction> alwaysRecomputeHumidity(simulation::AirconIterationContext&) {
    return simulation::AirconIterationAction::RecomputeForSupplyHumidity;
}

int candidateCall = 0;
std::optional<simulation::AirconIterationAction> convergingCandidates(simulation::AirconIterationContext&) {
    ++candidateCall;
    if (candidateCall == 5) return simulation::AirconIterationAction::RecomputeForCapacity;
    if (candidateCall == 10) return simulation::AirconIterationAction::Accept;
    return simulation::AirconIterationAction::RecomputeForSupplyHumidity;
}

std::vector<std::optional<double>> triedHeatingBands;
std::size_t rejectedHeatingAttempts = 0;

std::vector<std::string> coldOutletModes;
bool failColdOutletRetry = false;

std::optional<simulation::AirconIterationAction> coldOutletTrial(simulation::AirconIterationContext& ctx) {
    auto& unit = ctx.thermal.getNode("AC");
    auto& room = ctx.thermal.getNode("ROOM");
    coldOutletModes.push_back(toWireString(unit.current_mode));
    expectTrue(room.current_t == 19.8 && room.current_x == 0.005 &&
               ctx.ventilation.getNode("ROOM").current_p == 2.0,
               "cold outlet retry restores the initial coupled state");
    if (unit.current_mode != AirconRequestedMode::Off) {
        room.current_t = -92.0;
        room.current_x = 0.02;
        ctx.ventilation.getNode("ROOM").current_p = 20.0;
        throw simulation::OppositeModeOutletTemperatureError(
            unit.current_mode == AirconRequestedMode::Heating ? "node=OUT, T_C=-92" : "node=OUT, T_C=121", unit.key);
    }
    expectTrue(!unit.on, "cold outlet retry disables the affected heater");
    if (failColdOutletRetry) throw simulation::ThermalDomainError("node=OUT, T_C=-83");
    return simulation::AirconIterationAction::Accept;
}
std::optional<simulation::AirconIterationAction> heatingRetryTrial(simulation::AirconIterationContext& ctx) {
    triedHeatingBands.push_back(ctx.heatingRestartBandK);
    auto& room = ctx.thermal.getNode("ROOM");
    auto& unit = ctx.thermal.getNode("AC");
    auto& duct = ctx.ventilation.getGraph();
    auto& branch = duct[*duct.edges().begin()];
    expectTrue(room.current_t == 19.8 && room.current_x == 0.005 && room.current_w == 0.4,
               "heating retry restores the room state");
    expectTrue(ctx.ventilation.getNode("ROOM").current_p == 2.0 &&
               branch.q_max == 0.3 && branch.current_vol == 0.0,
               "heating retry restores pressure and air-path settings");
    expectTrue(!unit.on, "heating retry restores the equipment state");
    if (triedHeatingBands.size() <= rejectedHeatingAttempts) {
        room.current_t = 29.0;
        room.current_x = 0.02;
        room.current_w = 1.0;
        ctx.ventilation.getNode("ROOM").current_p = 20.0;
        branch.q_max = 0.8;
        branch.current_vol = 0.05;
        unit.on = true;
        unit.required_heat_w = 900.0;
        return simulation::AirconIterationAction::RecomputeForControl;
    }
    return simulation::AirconIterationAction::Accept;
}

void testReverseDemand() {
    using namespace aircon::onoff;
    using Mode = AirconRequestedMode;
    const auto reverse = [](Mode mode, double load, double flow = .2, bool limited = false) {
        return reverseSetpointDemand(mode, true, load,
            buildRequiredHeatTrust(22., 22., 22., .05, limited, flow));
    };
    expectTrue(reverse(Mode::Heating, -2.) && reverse(Mode::Cooling, 2.), "both reversed loads");
    for (double q : {-500., 0., .01, kLoadDeadbandW, std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()})
        expectTrue(!reverse(Mode::Cooling, q), "cooling, negligible or invalid load");
    expectTrue(!reverse(Mode::Cooling, 2., -1.) && !reverse(Mode::Cooling, 2., 0.) &&
               !reverse(Mode::Heating, -2., .2, true) && !reverse(Mode::Off, 2.), "untrusted load");

    using simulation::detail::singleUntimedAuto;
    SimulationConstants c{};
    expectTrue(singleUntimedAuto(c,1,1) && !singleUntimedAuto(c,0,1) &&
               !singleUntimedAuto(c,1,2) && !singleUntimedAuto(c,2,2), "exclude fixed and multi-unit control");
    c.airconControlIntervalTimesteps = 2;
    expectTrue(!singleUntimedAuto(c,1,1), "respect control interval");
    c.airconControlIntervalTimesteps = 0;
    c.airconMinOnTimesteps = 1;
    expectTrue(!singleUntimedAuto(c,1,1), "respect minimum on time");
    c.airconMinOnTimesteps = 0;
    c.airconMinOffTimesteps = 1;
    expectTrue(!singleUntimedAuto(c,1,1), "respect minimum off time");

    simulation::detail::InnerCouplingState trial;
    auto sample = [&](int i, bool value) {
        return trial.history.sustainedReverseLoad(i, 3, [=] { return value; });
    };
    expectTrue(!sample(1,true) && !sample(2,false) && !sample(3,true), "isolated reversal");
    expectTrue(!sample(2,true) && !sample(3,false), "real demand restored");
    sample(2,true);
    trial.resetForAirflowRetry();
    expectTrue(!sample(3,true), "airflow retry invalidates history");
    expectTrue(!sample(2,true) && sample(3,true), "consecutive reversal at limit");
}

enum class FreeResponse { Inside, Restart, Failed };
FreeResponse response;
int trials;
std::optional<simulation::AirconIterationAction> reverseTrial(simulation::AirconIterationContext& ctx) {
    auto& room = ctx.thermal.getNode("ROOM");
    auto& unit = ctx.thermal.getNode("AC");
    ++trials;
    if (unit.current_mode != AirconRequestedMode::Off) {
        room.current_x = .04;
        throw simulation::ReverseLoadLimit(simulation::Error(
            simulation::ErrorCode::CouplingMaxIterations, "original ON failure"));
    }
    expectTrue(!unit.on && room.current_x == .005, "free response starts from initial state");
    if (response == FreeResponse::Failed)
        throw simulation::ThermalDomainError("failed free response");
    room.current_t = response == FreeResponse::Restart ? 30. : 23.;
    return simulation::AirconIterationAction::Accept;
}

void testRetryStateRoundTrip() {
    Graph thermal(2), ventilation(2);
    const auto first = ventilation.addEdge(0, 1);
    const auto second = ventilation.addEdge(1, 0);
    simulation::detail::CoupledNetworkRuntimeState saved;
    auto& unit = thermal[1];
    auto& fan = ventilation[first];
    unit.key = "AC";
    unit.type = "aircon";
    for (int pass = 1; pass <= 2; ++pass) {
        const double x = pass;
        thermal[0].current_t = 18 + x;
        thermal[0].heat_source = -x;
        ventilation[0].current_p = x;
        ventilation[1].current_x = x / 100;
        ventilation[1].current_w = x / 10;
        unit.current_mode = AirconRequestedMode::Heating;
        unit.current_pre_temp = 20 + x;
        unit.required_heat_w = 500 * x;
        unit.on = true;
        unit.aircon_control_state = AirconControlState::CapacityLimited;
        unit.aircon_moisture_removal_kg_s = x / 1000;
        unit.aircon_step.humidity_search = {x / 4, x / 2, -x, x};
        unit.aircon_step.humidity_overcool_hold = true;
        fan.flow_rate = -x;
        fan.advection_density_ratio = 1 + x / 10;
        fan.current_vol = x / 2;
        fan.p_max = x + 1;
        fan.p1 = x + 2;
        fan.q_max = x + 3;
        fan.q1 = x + 4;
        fan.fan_curve_rated = true;
        fan.p_max_rated = x + 5;
        fan.p1_rated = x + 6;
        fan.q_max_rated = x + 7;
        fan.q1_rated = x + 8;
        ventilation[second].flow_rate = x;
        saved.capture(thermal, ventilation);
        for (int attempt = 0; attempt < 2; ++attempt) {
            thermal[0].current_t = thermal[0].heat_source = 0;
            ventilation[0].current_p = ventilation[1].current_x = ventilation[1].current_w = 0;
            unit.current_mode = AirconRequestedMode::Off;
            unit.on = false;
            unit.current_pre_temp = unit.required_heat_w = unit.aircon_moisture_removal_kg_s = 0;
            unit.aircon_control_state = AirconControlState::Off;
            unit.aircon_step = {};
            fan = EdgeProperties{};
            fan.vol = {x, 99};
            ventilation[second].flow_rate = 0;
            saved.restore(thermal, ventilation);
            expectTrue(thermal[0].current_t == 18 + x && thermal[0].heat_source == -x &&
                       ventilation[0].current_p == x && ventilation[1].current_x == x / 100 &&
                       ventilation[1].current_w == x / 10, "retry node state");
            expectTrue(unit.on && unit.current_mode == AirconRequestedMode::Heating &&
                       unit.aircon_control_state == AirconControlState::CapacityLimited &&
                       unit.current_pre_temp == 20 + x && unit.required_heat_w == 500 * x &&
                       unit.aircon_moisture_removal_kg_s == x / 1000 &&
                       unit.aircon_step.humidity_search.low == x / 4 &&
                       unit.aircon_step.humidity_search.high == x / 2 &&
                       unit.aircon_step.humidity_search.errorLow == -x &&
                       unit.aircon_step.humidity_search.errorHigh == x &&
                       unit.aircon_step.humidity_overcool_hold, "retry equipment state");
            expectTrue(fan.flow_rate == -x && ventilation[second].flow_rate == x &&
                       fan.advection_density_ratio == 1 + x / 10 && fan.current_vol == x / 2 &&
                       fan.p_max == x + 1 && fan.p1 == x + 2 && fan.q_max == x + 3 && fan.q1 == x + 4 &&
                       fan.fan_curve_rated && fan.p_max_rated == x + 5 && fan.p1_rated == x + 6 &&
                       fan.q_max_rated == x + 7 && fan.q1_rated == x + 8, "retry fan curves and edge order");
            expectTrue(fan.vol.size() == 2 && fan.vol[0] == x && fan.vol[1] == 99, "restore leaves schedules alone");
        }
    }
    // A same-sized replacement can move an equipment node to another
    // index. Both graphs must be captured from their current topology.
    Graph replacement(2), ducts(2);
    replacement[0].type = ducts[1].type = "aircon";
    replacement[0].current_pre_temp = 21.;
    ducts[1].current_pre_temp = 23.;
    saved.capture(replacement, ducts);
    expectTrue(saved.thermalNodes.equipment.size() == 1 && saved.ventilationNodes.equipment.size() == 1,
               "store one control record per aircon, including units without a model");
    replacement[0].current_pre_temp = ducts[1].current_pre_temp = 0.;
    saved.restore(replacement, ducts);
    expectTrue(replacement[0].current_pre_temp == 21. && ducts[1].current_pre_temp == 23.,
               "refresh retry equipment indices after equal-size graph replacement");
}

void testHeatingRestartRetry(SimulationConstants constants) {
    constants.temperatureCalc = true;
    constants.maxAirconControlIterations = 1;
    VertexProperties room{}, unit{};
    room.key = "ROOM";
    room.type = "normal";
    room.current_t = 19.8;
    room.current_x = 0.005;
    room.current_w = 0.4;
    room.current_p = 2.0;
    unit.key = "AC";
    unit.type = "aircon";
    unit.model = "IDEAL";
    unit.set_node = room.key;
    unit.current_mode = AirconRequestedMode::Heating;
    unit.current_t = 19.8;
    unit.required_heat_w = 0.0;
    EdgeProperties branch{};
    branch.key = "duct";
    branch.source = room.key;
    branch.target = unit.key;
    branch.type = "fixed_flow";
    branch.q_max = 0.3;
    std::ostringstream logs;
    TimingList timings;
    VentilationNetwork ventilation;
    ThermalNetwork thermal;
    HumidityNetwork humidity;
    ContaminantNetwork contaminant;
    AirconController aircon;
    ventilation.buildFromData({room, unit}, {branch}, constants, logs);
    thermal.buildFromData({room, unit}, {}, {branch}, constants, logs);
    aircon.initializeModels(thermal, logs, 0);
    TimestepResult result;
    simulation::TimestepSolveMetrics metrics;
    const auto run = [&]() {
        runSimulation(ventilation, thermal, humidity, contaminant, aircon,
                      constants, result, logs, timings, "retry", &metrics);
    };

    simulation::test_hooks::ScopedAirconIterationOverride hook(heatingRetryTrial);
    triedHeatingBands.clear();
    rejectedHeatingAttempts = 4;
    run();
    expectTrue(triedHeatingBands == std::vector<std::optional<double>>{0.1, 0.2, 0.3, 0.4, 0.5},
               "ordinary heating retries in 0.1 K increments up to 0.5 K");
    const auto& retry = metrics.timestepRetryDiagnostics;
    expectTrue(metrics.solveTimesteps == 1 && retry.count == 4 &&
               retry.events.at(0).at("accepted") == false &&
               retry.events.at(0).at("previous_band_k") == 0.1 &&
               retry.events.at(0).at("retry_band_k") == 0.2 &&
               retry.events.at(0).at("retry_error_code") == "aircon_max_iterations" &&
               retry.last.at("retry_band_k") == 0.5 &&
               retry.last.at("accepted") == true,
               "only the accepted retry commits the timestep");

    triedHeatingBands.clear();
    rejectedHeatingAttempts = 0;
    run();
    expectTrue(triedHeatingBands == std::vector<std::optional<double>>{0.1} &&
               metrics.timestepRetryDiagnostics.count == 0, "the next step starts at 0.1 K");

    constants.airconRestartBandExplicit = true;
    triedHeatingBands.clear();
    run();
    expectTrue(triedHeatingBands == std::vector<std::optional<double>>{std::nullopt},
               "explicit restart-band settings keep the caller's fixed band");

    constants.airconRestartBandExplicit = false;
    simulation::test_hooks::ScopedAirconIterationOverride failAll(alwaysRecomputeForCapacity);
    bool threw = false;
    try {
        run();
    } catch (const simulation::Error& e) {
        threw = e.code() == simulation::ErrorCode::AirconMaxIterations;
    }
    expectTrue(threw && metrics.timestepRetryDiagnostics.count == 4 &&
               metrics.timestepRetryDiagnostics.last.at("accepted") == false,
               "a failed retry terminates at the 0.5 K limit");

    // Exercise the independent OFF retry even with the caller's explicit band.
    thermal.getNode("ROOM").current_t = 19.8;
    thermal.getNode("ROOM").current_x = 0.005;
    ventilation.getNode("ROOM").current_p = 2.0;
    auto& ductUnit = thermal.getNode("AC");
    ductUnit.model = "DUCT_CENTRAL";
    ductUnit.in_node = ductUnit.outside_node = "ROOM";
    ductUnit.on = false;
    for (const auto* mode : {"heating", "cooling"}) {
        ductUnit.ac_spec["Q"][mode] = {{"min", 2.7}, {"mid", 3.8}, {"rtd", 7.7}};
        ductUnit.ac_spec["P"][mode] = {{"rtd", 2.1}};
        ductUnit.ac_spec["P_fan"][mode] = {{"mid", 0.19}, {"rtd", 0.24}};
        ductUnit.ac_spec["V_inner"][mode] = {{"mid", 0.35}, {"dsgn", 0.36}, {"rtd", 0.46}};
    }
    ductUnit.initializeAirconSpec();
    aircon.initializeModels(thermal, logs, 0);
    constants.airconRestartBandExplicit = true;
    simulation::test_hooks::ScopedAirconIterationOverride coldHook(coldOutletTrial);
    // A reverse trial cannot justify shutdown while the free room
    // still needs heat. Then check the same retry at zero demand.
    ductUnit.current_requested_pre_temp = ductUnit.current_pre_temp = 21.;
    coldOutletModes.clear();
    threw = false;
    try {
        run();
    } catch (const simulation::OppositeModeOutletTemperatureError&) {
        threw = true;
    }
    expectTrue(threw && metrics.offOutletRetryRejected == 1 &&
               coldOutletModes == std::vector<std::string>{"HEATING", "OFF"},
               "free room demand rejects a provisional shutdown");
    ductUnit.current_requested_pre_temp = ductUnit.current_pre_temp = 19.8;
    coldOutletModes.clear();
    run();
    expectTrue(coldOutletModes == std::vector<std::string>{"HEATING", "OFF"} &&
               metrics.timestepRetryDiagnostics.last.at("kind") == "cold_outlet_off_retry" &&
               metrics.timestepRetryDiagnostics.last.at("accepted") == true &&
               metrics.offOutletRetryAccepted == 1 && metrics.offOutletRetryRejected == 0 &&
               thermal.getNode("AC").current_mode == AirconRequestedMode::Heating && !thermal.getNode("AC").on,
               "the accepted OFF retry is limited to the current timestep");

    coldOutletModes.clear();
    failColdOutletRetry = true;
    threw = false;
    try {
        run();
    } catch (const simulation::ThermalDomainError&) {
        threw = true;
    }
    failColdOutletRetry = false;
    expectTrue(threw && coldOutletModes == std::vector<std::string>{"HEATING", "OFF"} &&
               metrics.timestepRetryDiagnostics.last.at("accepted") == false &&
               metrics.offOutletRetryAccepted == 0 && metrics.offOutletRetryRejected == 1 &&
               thermal.getNode("AC").current_mode == AirconRequestedMode::Heating,
               "a failed OFF retry restores the schedule and stops without looping");

    ductUnit.current_mode = AirconRequestedMode::Cooling;
    coldOutletModes.clear();
    run();
    expectTrue(coldOutletModes == std::vector<std::string>{"COOLING", "OFF"} &&
               metrics.timestepRetryDiagnostics.last.at("kind") == "hot_outlet_off_retry" &&
               metrics.timestepRetryDiagnostics.last.at("accepted") == true &&
               metrics.offOutletRetryAccepted == 1 &&
               ductUnit.current_mode == AirconRequestedMode::Cooling && !ductUnit.on,
               "an opposite high-temperature outlet in cooling gets the same bounded OFF retry");

    simulation::test_hooks::ScopedAirconIterationOverride reverseHook(reverseTrial);
    ductUnit.auto_setpoints.emplace(20., 27.);
    for (auto scenario : {FreeResponse::Failed, FreeResponse::Restart, FreeResponse::Inside}) {
        for (int budget : {1, 2}) {
            constants.maxAirconControlIterations = budget;
            ductUnit.current_mode = AirconRequestedMode::Auto;
            ductUnit.on = true;
            thermal.getNode("ROOM").current_t = 27.;
            thermal.getNode("ROOM").current_x = .005;
            response = scenario;
            trials = 0;
            bool original = false;
            try {
                run();
            } catch (const simulation::Error& e) {
                original = e.code() == simulation::ErrorCode::CouplingMaxIterations &&
                           std::string(e.what()) == "original ON failure";
            }
            expectTrue(trials == budget, "free solve uses existing AUTO budget");
            if (budget == 2 && scenario == FreeResponse::Inside) {
                expectTrue(!original && !ductUnit.on && thermal.getNode("ROOM").current_t == 23.,
                           "accepted free response");
            } else {
                expectTrue(original && ductUnit.on && ductUnit.current_mode == AirconRequestedMode::Auto &&
                           thermal.getNode("ROOM").current_t == 27. && thermal.getNode("ROOM").current_x == .005,
                           "failed or restarting free response restores original state and error");
            }
        }
    }
}

std::optional<simulation::AirconIterationAction> acceptImmediately(simulation::AirconIterationContext&) {
    return simulation::AirconIterationAction::Accept;
}

std::size_t countOccurrences(const std::string& text, const std::string& needle) {
    std::size_t count = 0;
    for (auto pos = text.find(needle); pos != std::string::npos; pos = text.find(needle, pos + needle.size())) ++count;
    return count;
}

// 受理検査は同一状態に対して 1 回だけ行い、合格ログ「最終状態整合」はタイムステップあたり
// ちょうど 1 回出る（検査の再実行を避けても出力は変わらない）。
void testAcceptedStateLoggedOncePerTimestep(SimulationConstants constants) {
    constants.temperatureCalc = true;
    constants.logVerbosity = 1;
    VertexProperties room{};
    room.key = "ROOM";
    room.type = "normal";
    room.current_t = 20.0;
    room.current_x = 0.005;
    std::ostringstream logs;
    TimingList timings;
    VentilationNetwork ventilation;
    ThermalNetwork thermal;
    HumidityNetwork humidity;
    ContaminantNetwork contaminant;
    AirconController aircon;
    ventilation.buildFromData({room}, {}, constants, logs);
    thermal.buildFromData({room}, {}, {}, constants, logs);
    aircon.initializeModels(thermal, logs, 0);
    TimestepResult result;
    simulation::test_hooks::ScopedAirconIterationOverride hook(acceptImmediately);
    runSimulation(ventilation, thermal, humidity, contaminant, aircon,
                  constants, result, logs, timings, "once");
    const std::string text = logs.str();
    expectTrue(countOccurrences(text, "最終状態整合") == 1,
               "accepted-state summary is logged exactly once per accepted timestep");
    expectTrue(countOccurrences(text, "熱の受理検査不合格") == 0, "accepted state has no thermal rejection log");
}

} // namespace

int main() {
    testReverseDemand();
    testRetryStateRoundTrip();
    {
        ArtifactIO::OutputSchema schema;
        schema.temperatureKeys = {"A", "B", "C"};
        schema.flowRateKeys = {"ab", "bc"};
        schema.pressureKeys = {"A"};
        schema.airconPowerKeys = {"AC"};
        ArtifactIO::OutputSelection selection;
        TimestepResult result;
        result.temperature = {1, 2, 3};
        selection.initialize(nlohmann::json::object(), schema);
        selection.apply(result);
        expectTrue(result.temperature.size() == 3, "default all outputs");
        selection.initialize({{"output_selection", {
            {"thermal_temperature", {"C", "B"}}, {"vent_flow_rate", {"bc"}}, {"aircon_power", true}
        }}}, schema);
        expectTrue(schema.temperatureKeys == std::vector<std::string>({"B", "C"}) &&
                   schema.pressureKeys.empty(), "schema follows full output order");
        for (int step = 0; step < 3; ++step) {
            const float x = static_cast<float>(step);
            result.temperature = {x, x + 1, x + 2};
            result.flowRate = {x, -x};
            result.pressure = {x};
            result.airconPower = {x};
            selection.apply(result);
            expectTrue(result.temperature == std::vector<float>({x + 1, x + 2}) &&
                       result.flowRate == std::vector<float>({-x}) && result.pressure.empty() &&
                       result.airconPower == std::vector<float>({x}), "selected values across timesteps");
        }
        for (const auto& rule : std::vector<nlohmann::json>{
                 {{"unknown", true}}, {{"thermal_temperature", {"Z"}}},
                 {{"thermal_temperature", {"B", "B"}}}, {{"aircon_power", false}}}) {
            auto copy = schema;
            try {
                selection.initialize({{"output_selection", rule}}, copy);
                fail("invalid output selection accepted");
            } catch (const std::invalid_argument&) {}
        }
    }
    {
        TimestepResult scratch;
        scratch.temperatureLayer = {1.f, 2.f};
        scratch.airconPower = {10.f};
        scratch.massFlowRate = {3.f};
        scratch.humidityX = {0.01f};
        scratch.concentrationFlux = {4.f};
        scratch.heatBalanceMap["room"] = 1.;
        const auto capacity = scratch.temperatureLayer.capacity();
        scratch.clearForReuse();
        expectTrue(scratch.temperatureLayer.capacity() == capacity, "output capacity retained");
        expectTrue(scratch.temperatureLayer.empty() && scratch.airconPower.empty() &&
                   scratch.massFlowRate.empty() && scratch.humidityX.empty() &&
                   scratch.concentrationFlux.empty() && scratch.heatBalanceMap.empty(),
                   "previous timestep series cleared");
    }
    SimulationConstants constants{};
    constants.logVerbosity = 0;
    constants.pressureCalc = false;
    constants.temperatureCalc = false;
    constants.humidityCalc = false;
    constants.concentrationCalc = false;
    constants.moistureCouplingEnabled = false;
    constants.maxInnerIterations = 5;
    constants.maxCouplingIterations = 5;
    constants.maxAirconControlIterations = 3;
    constants.ventilationTolerance = 1e-3;
    constants.thermalTolerance = 1e-3;
    constants.convergenceTolerance = 1e-3;

    VentilationNetwork vent;
    ThermalNetwork thermal;
    HumidityNetwork humidity;
    ContaminantNetwork contaminant;
    AirconController aircon;
    std::ostringstream logs;
    TimingList timings;
    TimestepResult result;

    // 空トポロジでも runSimulation 全体を通し、外側上限で必ず失敗することを確認する。
    vent.buildFromData({}, {}, constants, logs);
    thermal.buildFromData({}, {}, {}, constants, logs);

    simulation::test_hooks::ScopedAirconIterationOverride hook(alwaysRecomputeForCapacity);

    bool threw = false;
    try {
        runSimulation(vent, thermal, humidity, contaminant, aircon, constants, result, logs, timings, "integ");
    } catch (const simulation::Error& e) {
        threw = true;
        expectTrue(e.code() == simulation::ErrorCode::AirconMaxIterations,
                   "runSimulation: AirconMaxIterations code");
        expectTrue(std::string(e.what()).find("Aircon control did not converge") != std::string::npos,
                   "runSimulation: message");
    } catch (const std::exception& e) {
        fail(std::string("unexpected exception: ") + e.what());
    }

    expectTrue(threw, "runSimulation must throw AirconMaxIterations via ensureOuterAirconLoopConverged");

    {
        simulation::test_hooks::ScopedAirconIterationOverride humidityHook(alwaysRecomputeHumidity);
        simulation::TimestepSolveMetrics metrics;
        bool humidityFailed = false;
        try {
            runSimulation(vent, thermal, humidity, contaminant, aircon, constants, result, logs, timings, "boundary", &metrics);
        } catch (const simulation::Error& e) {
            humidityFailed = e.code() == simulation::ErrorCode::HumidityNotConverged;
        }
        expectTrue(humidityFailed, "nonconverging boundary has a bounded solve");
        expectTrue(metrics.outerIterations == 5, "boundary uses coupling limit, not control limit");
    }
    {
        simulation::test_hooks::ScopedAirconIterationOverride candidateHook(convergingCandidates);
        simulation::TimestepSolveMetrics metrics;
        try {
            runSimulation(vent, thermal, humidity, contaminant, aircon, constants, result, logs, timings, "candidates", &metrics);
            expectTrue(metrics.outerIterations == 10, "boundary evaluations do not exhaust control search budget");
        } catch (const std::exception& e) {
            fail(std::string("converging candidates failed: ") + e.what());
        }
    }

    try {
        testHeatingRestartRetry(constants);
    } catch (const std::exception& e) {
        fail(std::string("heating restart retry failed: ") + e.what());
    }
    try {
        testAcceptedStateLoggedOncePerTimestep(constants);
    } catch (const std::exception& e) {
        fail(std::string("accepted-state log test failed: ") + e.what());
    }
    if (g_failures == 0) {
        std::cout << "[OK] all tests passed\n";
        return 0;
    }
    std::cerr << "[DONE] failures=" << g_failures << "\n";
    return 1;
}
