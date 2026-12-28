#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <filesystem>
#include <unistd.h>

#include <nlohmann/json.hpp>

#include "app/vtsimnx_app.h"
#include "core/auto_hvac.h"
#include "core/trial_mode.h"

namespace {

int g_failures = 0;

void fail(const std::string& msg) {
    ++g_failures;
    std::cerr << "[FAIL] " << msg << "\n";
}

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) fail(msg);
}

static std::string readAll(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::in | std::ios::binary);
    if (!ifs) throw std::runtime_error("failed to open: " + p.string());
    std::string s;
    ifs.seekg(0, std::ios::end);
    const std::streampos n = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    s.resize(static_cast<size_t>(n));
    if (n > 0) ifs.read(&s[0], n);
    return s;
}

static size_t countOccurrences(const std::string& haystack, const std::string& needle) {
    if (needle.empty()) return 0;
    size_t count = 0;
    size_t pos = 0;
    while (true) {
        pos = haystack.find(needle, pos);
        if (pos == std::string::npos) break;
        ++count;
        pos += needle.size();
    }
    return count;
}

} // namespace

int main() {
    using nlohmann::json;
    namespace fs = std::filesystem;

    const fs::path base = fs::temp_directory_path() / ("vtsimnx_app_smoke_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base, ec);
    if (ec) {
        std::cerr << "[FAIL] failed to create temp dir: " << base.string() << " (" << ec.message() << ")\n";
        return 1;
    }

    const fs::path inputPath = base / "input.json";
    const fs::path outputPath = base / "output.json";

    // 最小入力（calc_flag は false でOK。ノード/ブランチは空配列でOK）
    json cfg = {
        {"simulation",
         {{"log", {{"verbosity", 0}}},
          {"index",
           {{"start", "2020-01-01T00:00:00"},
            {"end", "2020-01-01T00:00:01"},
            {"timestep", 1},
            {"length", 1}}},
          {"tolerance", {{"ventilation", 1e-3}, {"thermal", 1e-3}, {"convergence", 1e-3}}},
          {"calc_flag", {{"p", false}, {"t", false}, {"x", false}, {"c", false}}}}},
        {"nodes", json::array()},
        {"ventilation_branches", json::array()},
        {"thermal_branches", json::array()},
    };

    {
        std::ofstream ofs(inputPath, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!ofs) {
            fail("failed to open inputPath");
        } else {
            ofs << cfg.dump(2) << "\n";
        }
    }

    const int rc = runVtsimnxSolverApp(inputPath.c_str(), outputPath.c_str());
    expectTrue(rc == 0, "runVtsimnxSolverApp returns 0");

    expectTrue(fs::exists(outputPath), "output.json exists");
    if (fs::exists(outputPath)) {
        const json out = json::parse(readAll(outputPath));
        expectTrue(out.contains("status") && out["status"].is_string(), "output.status exists");
        expectTrue(out["status"] == "ok", "output.status == ok");
        expectTrue(out.contains("artifact_dir") && out["artifact_dir"].is_string(), "output.artifact_dir exists");
        expectTrue(out.contains("result_files") && out["result_files"].is_object(), "output.result_files exists");
        expectTrue(out["result_files"].contains("schema"), "output.result_files.schema exists");
        expectTrue(out.at("pressure_diagnostics").at("event_count") == 0,
                   "success exposes an empty diagnostics report");

        if (out.contains("artifact_dir") && out["artifact_dir"].is_string()) {
            const fs::path artifactDir = base / out["artifact_dir"].get<std::string>();
            expectTrue(fs::exists(artifactDir), "artifact_dir exists");
            const fs::path schemaPath = artifactDir / "schema.json";
            expectTrue(fs::exists(schemaPath), "schema.json exists");
        }
    }

    // Format 5 always publishes the same binary series, including empty
    // series. Only mass flow is omitted for explicit volume balance.
    for (bool volume : {false, true}) {
        auto input = cfg;
        if (volume) input["simulation"]["ventilation_balance"] = "volume";
        const auto path = base / (volume ? "volume.json" : "mass.json");
        const auto output = base / (volume ? "volume-out.json" : "mass-out.json");
        std::ofstream(path) << input.dump();
        expectTrue(runVtsimnxSolverApp(path.c_str(), output.c_str()) == 0, "output manifest run");
        const auto result = json::parse(readAll(output));
        const auto dir = base / result.at("artifact_dir").get<std::string>();
        const auto& files = result.at("result_files");
        expectTrue(files.size() == (volume ? 29u : 30u), "manifest entry count including schema");
        expectTrue(files.contains("vent_mass_flow_rate") == !volume, "mass manifest selection");
        expectTrue(fs::exists(dir / "vent.mass_flow_rate.f32.bin") == !volume, "mass artifact selection");
        for (const auto& item : files.items()) {
            const auto name = item.value().get<std::string>();
            expectTrue(fs::is_regular_file(dir / name), "missing artifact " + name);
        }
    }

    // A constant inlet into a room with no outlet cannot balance at any pressure.
    // Diagnostics must survive the failed timestep even with verbosity zero.
    auto badPressure = cfg;
    badPressure["simulation"]["calc_flag"]["p"] = true;
    badPressure["nodes"] = json::array({
        {{"key", "EXT"}, {"type", "normal"}, {"p", 10.0}},
        {{"key", "ROOM"}, {"type", "normal"}, {"calc_p", true}, {"p", 0.0}},
    });
    badPressure["ventilation_branches"] = json::array({
        {{"key", "EXT->ROOM"}, {"source", "EXT"}, {"target", "ROOM"},
         {"type", "fixed_flow"}, {"vol", 0.1}},
    });
    const auto pressureInput = base / "pressure_error_input.json";
    const auto pressureOutput = base / "pressure_error_output.json";
    std::ofstream(pressureInput) << badPressure.dump();
    (void)runVtsimnxSolverApp(pressureInput.c_str(), pressureOutput.c_str());
    const auto pressureError = json::parse(readAll(pressureOutput));
    expectTrue(pressureError.value("status", "") == "error" &&
               pressureError.value("error_code", "") == "pressure_not_converged",
               "pressure failure code is preserved");
    const auto& final = pressureError.at("pressure_diagnostics").at("last_event");
    expectTrue(final.at("kind") == "final_rejection" && final.at("timestep") == 1 &&
               final.at("accepted") == false && final.at("worst_residual").at("node") == "ROOM",
               "log disabled: last event identifies the failing node and timestep");

    // 各タイムステップの先頭で applyPreset() が走ることを確認する。
    // 期待: 長さ2ステップなら「エアコン設定（初期化）」ログが2回出る。
    const fs::path inputPath2 = base / "input_aircon_each_step.json";
    const fs::path outputPath2 = base / "output_aircon_each_step.json";
    json cfg2 = {
        {"simulation",
         {{"log", {{"verbosity", 1}}},
          {"index",
           {{"start", "2020-01-01T00:00:00"},
            {"end", "2020-01-01T00:00:01"},
            {"timestep", 1},
            {"length", 2}}},
          {"tolerance", {{"ventilation", 1e-3}, {"thermal", 1e-3}, {"convergence", 1e-3}}},
          {"calc_flag", {{"p", false}, {"t", true}, {"x", false}, {"c", false}}}}},
        {"nodes",
         json::array({
             {
                 {"key", "outside"},
                 {"type", "normal"},
                 {"t", 5.0},
             },
             {
                 {"key", "room"},
                 {"type", "normal"},
                 {"calc_t", true},
                 {"t", 22.0},
             },
             {
                 {"key", "ac1"},
                 {"type", "aircon"},
                 {"in_node", "room"},
                 {"set_node", "room"},
                 {"outside_node", "outside"},
                 {"model", "CRIEPI"},
                 {"mode", json::array({"HEATING", "HEATING"})},
                 {"pre_temp", 20.0},
                 {"ac_spec",
                  {
                      {"Q",
                       {{"cooling", {{"min", 0.7}, {"rtd", 2.2}, {"max", 3.3}}},
                        {"heating", {{"min", 0.7}, {"rtd", 2.5}, {"max", 5.4}}}}},
                      {"P",
                       {{"cooling", {{"min", 0.095}, {"rtd", 0.395}, {"max", 0.78}}},
                        {"heating", {{"min", 0.095}, {"rtd", 0.39}, {"max", 1.36}}}}},
                      {"V_inner",
                       {{"cooling", {{"rtd", 0.2016666666667}}},
                        {"heating", {{"rtd", 0.2016666666667}}}}},
                      {"V_outer",
                       {{"cooling", {{"rtd", 0.47}}},
                        {"heating", {{"rtd", 0.47}}}}},
                  }},
             },
         })},
        {"ventilation_branches", json::array()},
        {"thermal_branches",
         json::array({
             {
                 {"key", "outside_to_room"},
                 {"type", "conductance"},
                 {"source", "outside"},
                 {"target", "room"},
                 {"conductance", 1.0},
             },
             {
                 {"key", "room_to_ac1"},
                 {"type", "conductance"},
                 {"source", "room"},
                 {"target", "ac1"},
                 {"conductance", 1.0},
             },
         })},
    };
    {
        std::ofstream ofs(inputPath2, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!ofs) {
            fail("failed to open inputPath2");
        } else {
            ofs << cfg2.dump(2) << "\n";
        }
    }
    const int rc2 = runVtsimnxSolverApp(inputPath2.c_str(), outputPath2.c_str());
    expectTrue(rc2 == 0, "runVtsimnxSolverApp(aircon each step) returns 0");
    expectTrue(fs::exists(outputPath2), "output_aircon_each_step.json exists");
    if (fs::exists(outputPath2)) {
        const json out2 = json::parse(readAll(outputPath2));
        expectTrue(out2.contains("status") && out2["status"] == "ok", "output2.status == ok");
        if (out2.contains("artifact_dir") && out2["artifact_dir"].is_string()) {
            const fs::path artifactDir2 = base / out2["artifact_dir"].get<std::string>();
            // Compare the exact float32 bytes at both timesteps against the full run.
            const auto full = json::parse(readAll(artifactDir2 / "schema.json"));
            const auto& keys = full.at("series").at("thermal_temperature").at("keys");
            std::size_t room = 0;
            while (room < keys.size() && keys.at(room) != "room") ++room;
            expectTrue(room < keys.size(), "room column in full output");
            auto subset = cfg2;
            subset["simulation"]["output_selection"] = {
                {"thermal_temperature", json::array({"room"})}, {"aircon_power", true},
                {"aircon_sensible_heat", true}, {"aircon_latent_heat", true}, {"humidity_x", true}};
            const auto src = base / "subset.json";
            const auto dst = base / "selected.json";
            std::ofstream(src) << subset.dump();
            const int status = runVtsimnxSolverApp(src.c_str(), dst.c_str());
            expectTrue(status == 0, "selected output run");
            if (status == 0 && room < keys.size()) {
                const auto out = json::parse(readAll(dst));
                const auto dir = base / out.at("artifact_dir").get<std::string>();
                const auto selected = json::parse(readAll(dir / "schema.json"));
                expectTrue(selected.at("length") == 2 &&
                           selected.at("series").at("thermal_temperature").at("keys") == json::array({"room"}),
                           "selected schema and length");
                const auto bytes = [](const fs::path& folder, const json& manifest, const char* name) {
                    return readAll(folder / manifest.at("result_files").at(name).get<std::string>());
                };
                const auto temperatures = bytes(artifactDir2, out2, "thermal_temperature");
                expectTrue(bytes(dir, out, "thermal_temperature") ==
                           temperatures.substr(room * 4, 4) + temperatures.substr((keys.size() + room) * 4, 4),
                           "room temperature bytes");
                for (const auto* field : {"aircon_sensible_heat", "aircon_latent_heat", "aircon_power"})
                    expectTrue(bytes(dir, out, field) == bytes(artifactDir2, out2, field), field);
                expectTrue(bytes(dir, out, "aircon_cop").empty(), "excluded series");
            }
            const fs::path logPath2 = artifactDir2 / "solver.log";
            expectTrue(fs::exists(logPath2), "solver.log exists for output2");
            if (fs::exists(logPath2)) {
                const std::string logText = readAll(logPath2);
                const size_t modelInitCount = countOccurrences(logText, "モデル初期化完了");
                const size_t initCount = countOccurrences(logText, "エアコン設定（初期化）");
                expectTrue(modelInitCount == 1, "aircon model initializes once");
                expectTrue(initCount == 2, "applyPreset log appears once per timestep (2 times)");
                // 初期状態が改善されると、再計算ログが出ないケースもあるため必須にはしない。
                const bool hasRecomputeLog =
                    (logText.find("制御の修正が行われました。再計算を実行します。") != std::string::npos);
                const bool hasLoopConvergedLog =
                    (logText.find("圧力-温度連成計算-エアコン制御ループ 1 が収束しました。") != std::string::npos);
                expectTrue(hasRecomputeLog || hasLoopConvergedLog,
                           "simulation runner should either recompute or converge in first loop");
            }
        }
    }

    {
        using Selector = coupled_solver::AutoHvac;
        using State = Selector::State;
        Selector selector;
        expectTrue(!selector.choose(State::Duct), "active duct uses ordinary flow trials");
        selector.observe(State::Single, true, false);
        expectTrue(selector.choose(State::Single), "isolated miss permits the next trial");
        selector.observe(State::Single, true, false);
        for (int delay : {4, 8, 16, 32, 32}) {
            for (int i = 0; i < delay; ++i) {
                expectTrue(!selector.choose(State::Single), "state-local cooldown");
                expectTrue(selector.choose(State::Idle) && selector.choose(State::Multiple),
                           "other states retain Newton");
                selector.observe(State::Idle, true, true);
                selector.observe(State::Single, false, false);
            }
            expectTrue(selector.choose(State::Single), "bounded retry");
            selector.observe(State::Single, true, false);
        }
        for (int i = 0; i < 32; ++i) selector.observe(State::Single, false, false);
        selector.observe(State::Single, true, true);
        selector.observe(State::Single, true, false);
        expectTrue(selector.choose(State::Single), "success clears failure history");
    }

    {
        using coupled_solver::Method;
        using coupled_solver::TrialMode;
        for (auto name : {"auto_hvac", "newton_hvac"}) {
            const TrialMode mode(name);
            expectTrue(mode.usesHvacLoads() && mode.coupledHvac() && mode.method() == Method::CoupledNewton,
                       "HVAC comparison uses equipment loads and coupled Newton");
        }
        const TrialMode sequential("sequential_hvac"), moist("newton_moist_coupled");
        expectTrue(sequential.usesHvacLoads() && !sequential.coupledHvac() && !sequential.method(),
                   "sequential comparison retains only equipment loads");
        expectTrue(!moist.usesHvacLoads() && !moist.coupledHvac() && moist.method() == Method::CoupledNewton,
                   "moist PTX does not request the HVAC comparison controls");
        expectTrue(TrialMode("newton").method() == Method::Newton &&
                   TrialMode("newton_direct").method() == Method::DirectNewton, "PT methods");
        for (auto name : {"", "0", "unknown"})
            expectTrue(!TrialMode(name).usesHvacLoads() && !TrialMode(name).method(), "no Newton trial");
    }

    // Exercise the real zero-based outer loop; a direct call to predict() cannot
    // detect a prediction accidentally scheduled for the second outer pass.
    {
        json model = json::parse(R"({
          "simulation":{"log":{"verbosity":2},
            "index":{"start":"2026-01-01 00:00:00","end":"2026-01-01 01:00:00","timestep":3600,"length":1},
            "tolerance":{"ventilation":1e-9,"thermal":1e-6,"convergence":1e-6},
            "calc_flag":{"p":true,"t":true,"x":false,"c":false}},
          "nodes":[
            {"key":"A","type":"normal","calc_p":true,"calc_t":true,"p":0,"t":21},
            {"key":"L","type":"normal","p":2,"t":8},
            {"key":"R","type":"normal","p":-2,"t":8}],
          "ventilation_branches":[
            {"key":"A->L","source":"A","target":"L","type":"gap","a":0.009,"n":1.5,"h_from":0.2,"h_to":0.2},
            {"key":"A->R","source":"A","target":"R","type":"simple_opening","area":0.014,"alpha":0.65,"h_from":2.6,"h_to":2.6}],
          "thermal_branches":[
            {"key":"A->L","source":"A","target":"L","type":"conductance","conductance":140},
            {"key":"L->A","source":"L","target":"A","type":"heat_generation","heat_generation":1850}]
        })");
        const auto input = base / "predict.json";
        std::ofstream(input) << model.dump();
        for (std::string mode : {"newton", "newton_direct"}) {
            const auto output = base / (mode + ".json");
            setenv("VTSIMNX_BETA_COUPLING", mode.c_str(), 1);
            const auto status = runVtsimnxSolverApp(input.c_str(), output.c_str());
            unsetenv("VTSIMNX_BETA_COUPLING");
            expectTrue(status == 0, mode + " CLI");
            if (status != 0) continue;
            const auto result = json::parse(readAll(output));
            const auto log = readAll(base / result.at("artifact_dir").get<std::string>() / "solver.log");
            expectTrue(countOccurrences(log, "[beta-coupling] " + mode + " accepted=1") == 1,
                       mode + " must predict exactly once on the first outer pass");
            if (mode != "newton_direct") {
                expectTrue(countOccurrences(log, " method=newton ") == 1 &&
                           countOccurrences(log, " direct=0") == 1,
                           mode + " must use the common Newton warm start");
            }
            if (mode == "newton_direct") {
                expectTrue(countOccurrences(log, " direct=1") == 1 &&
                           result.at("metrics").at("coupled_iterations") == 1,
                           "direct Newton bypasses sequential solves");
            }
        }
        model["simulation"]["index"]["length"] = 16;
        model["simulation"]["index"]["end"] = "2026-01-01 15:00:00";
        std::ofstream(input) << model.dump();
        for (std::string mode : {"auto_hvac", "sequential_hvac"}) {
            const auto output = base / (mode + ".json");
            setenv("VTSIMNX_BETA_COUPLING",mode.c_str(),1);
            const auto status = runVtsimnxSolverApp(input.c_str(),output.c_str());
            unsetenv("VTSIMNX_BETA_COUPLING");
            expectTrue(status == 0, mode + " CLI");
            if (status != 0) continue;
            const auto result = json::parse(readAll(output));
            const auto log = readAll(base / result.at("artifact_dir").get<std::string>() / "solver.log");
            const auto& metrics = result.at("metrics");
            if (mode == "auto_hvac") {
                const auto& a = metrics.at("auto_hvac");
                expectTrue(a.at("steps")==16 && a.at("sequential")==0 &&
                           a.at("newton_selected")==16 && a.at("newton_attempted")==16 &&
                           a.at("by_state").at("idle").at("accepted")==16 &&
                           a.at("newton_accepted")==16 && a.at("fallback")==0 &&
                           countOccurrences(log,"[beta-coupling] auto_hvac accepted=1")==16,
                           "exactly one trial on selected steps only");
            } else {
                expectTrue(!metrics.contains("auto_hvac") && log.find("[beta-coupling]")==std::string::npos,
                           "fixed sequential mode must not predict");
            }
        }

        model["simulation"]["calc_flag"]["t"] = false;
        std::ofstream(input) << model.dump();
        const auto excluded = base / "excluded.json";
        setenv("VTSIMNX_BETA_COUPLING", "auto_hvac", 1);
        const auto status = runVtsimnxSolverApp(input.c_str(), excluded.c_str());
        unsetenv("VTSIMNX_BETA_COUPLING");
        expectTrue(status == 0, "pressure-only auto mode");
        if (status == 0) {
            const auto a = json::parse(readAll(excluded)).at("metrics").at("auto_hvac");
            expectTrue(a.at("by_state").at("excluded").at("ineligible") == 16 &&
                       a.at("sequential") == 16 && a.at("fallback") == 0,
                       "excluded timesteps are not failed Newton attempts");
        }
    }

    if (g_failures == 0) {
        std::cout << "[OK] all tests passed\n";
        return 0;
    }
    std::cerr << "[NG] failures=" << g_failures << "\n";
    return 1;
}


