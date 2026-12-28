// 入力時系列の float64 バイナリ（Issue #203）: 読み込みと、全 JSON 入力との出力一致。
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include <nlohmann/json.hpp>

#include "app/vtsimnx_app.h"
#include "parser/branches_parser.h"
#include "parser/input_series.h"
#include "parser/nodes_parser.h"

using nlohmann::json;
namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_failures;
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

std::string readAll(const fs::path& p) {
    std::ifstream ifs(p, std::ios::in | std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
}

void writeText(const fs::path& p, const std::string& s) {
    std::ofstream(p, std::ios::out | std::ios::binary | std::ios::trunc) << s;
}

void writeF64(const fs::path& p, const std::vector<double>& values) {
    std::ofstream ofs(p, std::ios::out | std::ios::binary | std::ios::trunc);
    for (double v : values) {
        unsigned char b[8];
        std::uint64_t bits = 0;
        std::memcpy(&bits, &v, 8);
        for (int i = 0; i < 8; ++i) b[i] = static_cast<unsigned char>((bits >> (8 * i)) & 0xFFu);
        ofs.write(reinterpret_cast<const char*>(b), 8);
    }
}

// Python 側 split_input_series と同じ規則で数値配列をプレースホルダへ移す
json splitToBinary(const json& cfg, const fs::path& jsonPath) {
    json slim = cfg;
    std::vector<double> values;
    json arrays = json::array();
    for (const char* section : {"nodes", "ventilation_branches", "thermal_branches"}) {
        if (!slim.contains(section)) continue;
        for (auto& item : slim[section]) {
            for (auto it = item.begin(); it != item.end(); ++it) {
                json& v = it.value();
                if (!v.is_array() || v.size() < 2 || it.key() == "mode" || it.key() == "enable") continue;
                arrays.push_back({values.size(), v.size()});
                for (const auto& e : v) values.push_back(e.get<double>());
                v = {{input_series::kPlaceholder, arrays.size() - 1}};
            }
        }
    }
    slim[input_series::kKey] = {
        {"format", input_series::kFormat}, {"version", input_series::kVersion},
        {"dtype", "float64"},              {"byte_order", "little"},
        {"values", values.size()},         {"arrays", arrays},
    };
    writeF64(jsonPath.parent_path() / (jsonPath.stem().string() + input_series::kFileSuffix), values);
    return slim;
}

json runApp(const fs::path& inputPath, const fs::path& outputPath) {
    const int rc = runVtsimnxSolverApp(inputPath.c_str(), outputPath.c_str());
    expectTrue(rc == 0, "runVtsimnxSolverApp returns 0: " + inputPath.filename().string());
    return json::parse(readAll(outputPath));
}

void expectSameArtifacts(const fs::path& base, const json& a, const json& b, const std::string& label) {
    expectTrue(a.value("status", "") == "ok", label + ": JSON input status ok");
    expectTrue(b.value("status", "") == "ok", label + ": binary input status ok");
    if (a.value("status", "") != "ok" || b.value("status", "") != "ok") {
        std::cerr << a.dump() << "\n" << b.dump() << "\n";
        return;
    }
    expectTrue(!a.contains("input_series") && b.contains("input_series"),
               label + ": only the binary run reports input_series");
    const fs::path dirA = base / a["artifact_dir"].get<std::string>();
    const fs::path dirB = base / b["artifact_dir"].get<std::string>();
    std::size_t nonEmpty = 0;
    for (auto it = a["result_files"].begin(); it != a["result_files"].end(); ++it) {
        const std::string name = it.value().get<std::string>();
        const std::string bytesA = readAll(dirA / name);
        const std::string bytesB = readAll(dirB / name);
        if (!bytesA.empty()) ++nonEmpty;
        expectTrue(bytesA == bytesB, label + ": identical artifact " + name);
    }
    expectTrue(nonEmpty >= 3, label + ": artifacts carry results");
}

std::vector<double> seriesOf(std::size_t n, const std::function<double(std::size_t)>& f) {
    std::vector<double> v(n);
    for (std::size_t i = 0; i < n; ++i) v[i] = f(i);
    return v;
}

json simulationBlock(std::size_t n, bool p, bool t) {
    return {{"log", {{"verbosity", 0}}},
            {"index",
             {{"start", "2020-01-01T00:00:00"}, {"end", "2020-01-02T23:00:00"}, {"timestep", 3600}, {"length", n}}},
            {"tolerance", {{"ventilation", 1e-6}, {"thermal", 1e-6}, {"convergence", 1e-6}}},
            {"calc_flag", {{"p", p}, {"t", t}, {"x", false}, {"c", false}}}};
}

json acSpec() {
    return {
        {"Q", {{"cooling", {{"min", 0.7}, {"rtd", 2.2}, {"max", 3.3}}},
               {"heating", {{"min", 0.7}, {"rtd", 2.5}, {"max", 5.4}}}}},
        {"P", {{"cooling", {{"min", 0.095}, {"rtd", 0.395}, {"max", 0.78}}},
               {"heating", {{"min", 0.095}, {"rtd", 0.39}, {"max", 1.36}}}}},
        {"V_inner", {{"cooling", {{"rtd", 0.2016666666667}}}, {"heating", {{"rtd", 0.2016666666667}}}}},
        {"V_outer", {{"cooling", {{"rtd", 0.47}}}, {"heating", {{"rtd", 0.47}}}}},
    };
}

void testEndToEnd(const fs::path& base) {
    constexpr std::size_t n = 48;
    const auto outdoorT = seriesOf(n, [](std::size_t i) { return 4.0 + 3.1 * std::sin(0.26 * i) + 1e-13 * i; });
    const auto vol = seriesOf(n, [](std::size_t i) { return 0.01 + 0.004 * std::cos(0.3 * i) + 1.0 / 3.0 * 1e-3; });
    const auto heat = seriesOf(n, [](std::size_t i) { return (i % 24 < 8) ? 0.0 : 123.456789 * std::sin(0.1 * i); });
    const auto preTemp = seriesOf(n, [](std::size_t i) { return (i % 2 == 0) ? 20.0 : 21.5; });

    // 圧力 + 温度（換気量・外気温・発熱の系列）
    json vent = {
        {"simulation", simulationBlock(n, true, true)},
        {"nodes", json::array({
                      {{"key", "outside"}, {"type", "normal"}, {"p", 0.0}, {"t", outdoorT}},
                      {{"key", "void"}, {"type", "normal"}, {"t", 0.0}},
                      {{"key", "room"}, {"type", "normal"}, {"calc_p", true}, {"calc_t", true},
                       {"p", 0.0}, {"t", 20.0}, {"v", 50.0}},
                  })},
        {"ventilation_branches", json::array({
                                     {{"key", "supply"}, {"type", "fixed_flow"}, {"source", "outside"},
                                      {"target", "room"}, {"vol", vol}},
                                     {{"key", "leak"}, {"type", "gap"}, {"source", "room"},
                                      {"target", "outside"}, {"a", 0.0005}, {"n", 1.5}},
                                 })},
        {"thermal_branches", json::array({
                                 {{"key", "wall"}, {"type", "conductance"}, {"source", "outside"},
                                  {"target", "room"}, {"conductance", 25.0}},
                                 {{"key", "gain"}, {"type", "heat_generation"}, {"source", "void"},
                                  {"target", "room"}, {"heat_generation", heat}},
                             })},
    };

    // 温度 + エアコン（設定温度・発熱の系列）
    json aircon = {
        {"simulation", simulationBlock(n, false, true)},
        {"nodes", json::array({
                      {{"key", "outside"}, {"type", "normal"}, {"t", outdoorT}},
                      {{"key", "void"}, {"type", "normal"}, {"t", 0.0}},
                      {{"key", "room"}, {"type", "normal"}, {"calc_t", true}, {"t", 18.0}},
                      {{"key", "ac1"}, {"type", "aircon"}, {"in_node", "room"}, {"set_node", "room"},
                       {"outside_node", "outside"}, {"model", "CRIEPI"},
                       {"mode", std::vector<std::string>(n, "HEATING")}, {"pre_temp", preTemp},
                       {"ac_spec", acSpec()}},
                  })},
        {"ventilation_branches", json::array()},
        {"thermal_branches", json::array({
                                 {{"key", "wall"}, {"type", "conductance"}, {"source", "outside"},
                                  {"target", "room"}, {"conductance", 20.0}},
                                 {{"key", "room_ac"}, {"type", "conductance"}, {"source", "room"},
                                  {"target", "ac1"}, {"conductance", 100.0}},
                                 {{"key", "gain"}, {"type", "heat_generation"}, {"source", "void"},
                                  {"target", "room"}, {"heat_generation", heat}},
                             })},
    };

    for (const auto& [label, cfg] : std::map<std::string, json>{{"vent", vent}, {"aircon", aircon}}) {
        const fs::path jsonInput = base / (label + "_json.json");
        const fs::path binInput = base / (label + "_bin.json");
        writeText(jsonInput, cfg.dump());
        writeText(binInput, splitToBinary(cfg, binInput).dump());
        const json outJson = runApp(jsonInput, base / ("out_" + label + "_json.json"));
        const json outBin = runApp(binInput, base / ("out_" + label + "_bin.json"));
        expectSameArtifacts(base, outJson, outBin, label);
        expectTrue(outJson.at("index") == cfg.at("simulation").at("index") &&
                   outBin.at("index") == outJson.at("index"), label + ": identical public index");
        bool timed = false;
        for (const auto& t : outBin.value("timings", json::array())) {
            timed = timed || t.value("name", "") == "load_input_series";
        }
        expectTrue(timed, label + ": load_input_series timing is reported");
    }
}

std::string loadError(json cfg, const fs::path& jsonPath) {
    try {
        (void)input_series::load(cfg, jsonPath);
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

void testLoad(const fs::path& base) {
    const fs::path jsonPath = base / "unit.json";
    const std::vector<double> values = {1.0, -0.0, 0.1, 1e-300, 2.5, 3.5};
    writeF64(base / "unit.series.f64.bin", values);
    const json meta = {{"format", input_series::kFormat}, {"version", 1}, {"dtype", "float64"},
                       {"byte_order", "little"},          {"values", 6}, {"arrays", {{0, 4}, {4, 2}}}};
    json cfg = {{"input_series", meta},
                {"nodes", json::array({{{"key", "a"}, {"t", {{"$series", 0}}}, {"p", 0.0}}})},
                {"thermal_branches", json::array({{{"key", "b"}, {"heat_generation", {{"$series", 1}}}}})}};

    const json before = cfg;
    const auto table = input_series::load(cfg, jsonPath);
    expectTrue(table.present() && table.arrays() == 2 && table.references() == 2, "table counts");
    expectTrue(cfg == before, "the input JSON is not expanded");
    const TimeSeries* t = table.find(cfg["nodes"][0]["t"]);
    bool bitIdentical = t && t->size() == 4;
    for (std::size_t i = 0; bitIdentical && i < 4; ++i) {
        const double v = (*t)[i];
        bitIdentical = std::memcmp(&v, &values[i], sizeof(double)) == 0;
    }
    expectTrue(bitIdentical, "values are bit-identical (including -0.0 and subnormal-range)");
    const TimeSeries* heat = table.find(cfg["thermal_branches"][0]["heat_generation"]);
    expectTrue(heat && heat->size() == 2 && heat->front() == 2.5 && heat->back() == 3.5, "branch series");
    expectTrue(table.find(cfg["nodes"][0]["p"]) == nullptr, "scalar fields are not references");

    const json plain = {{"nodes", json::array({{{"key", "a"}, {"t", json::array({1.0, 2.0})}}})}};
    expectTrue(!input_series::load(plain, jsonPath).present(), "inputs without input_series have no table");

    auto withMeta = [&](const std::string& key, const json& value) {
        json c = cfg;
        c["input_series"] = meta;
        if (value.is_null()) {
            c["input_series"].erase(key);
        } else {
            c["input_series"][key] = value;
        }
        return c;
    };
    auto expectError = [&](const json& c, const std::string& needle, const std::string& label) {
        const std::string msg = loadError(c, jsonPath);
        expectTrue(msg.find(needle) != std::string::npos, label + " (got: \"" + msg + "\")");
    };
    expectError(withMeta("version", 2), "unsupported version 2", "future version is rejected");
    expectError(withMeta("format", "other"), "format must be", "unknown format is rejected");
    expectError(withMeta("byte_order", "big"), "byte_order must be", "big endian is rejected");
    expectError(withMeta("values", 7), "size mismatch", "file size mismatch is rejected");
    expectError(withMeta("arrays", json::array({{0, 4}, {4, 3}})), "out of range", "array range is checked");
    expectError(withMeta("file", "../unit.series.f64.bin"), "plain file name", "paths outside the input dir are rejected");
    expectError(withMeta("file", "missing.bin"), "cannot open", "missing file is reported");
    {
        json c = withMeta("file", "unit.series.f64.bin");
        expectTrue(loadError(c, jsonPath).empty(), "explicit file name next to the JSON is accepted");
    }
    {
        json c = withMeta("version", 1);
        c["nodes"][0]["t"] = {{"$series", 5}};
        expectError(c, "index into arrays", "placeholder index is checked");
        c["input_series"]["arrays"] = json::array();
        expectError(c, "index into arrays (size 0)", "present empty table differs from absent table");
    }
    {
        json c = {{"nodes", json::array({{{"key", "a"}, {"t", {{"$series", 0}}}}})}};
        expectError(c, "has no input_series", "placeholder without input_series is rejected");
    }
}

// 同じ系列を参照する節点と枝は、複製した後も1本の配列を共有する。
void testParsersShareSeries(const fs::path& base) {
    const fs::path jsonPath = base / "share.json";
    writeF64(base / "share.series.f64.bin", {1.0, 2.0, 3.0, -1.0, 0.0});
    json cfg = {
        {"input_series", {{"format", input_series::kFormat}, {"version", 1}, {"dtype", "float64"},
                          {"byte_order", "little"}, {"values", 5}, {"arrays", {{0, 3}, {3, 2}}}}},
        {"nodes", json::array({{{"key", "a"}, {"type", "normal"}, {"t", {{"$series", 0}}}, {"c", {{"$series", 0}}}},
                               {{"key", "b"}, {"type", "normal"}, {"t", {{"$series", 0}}}}})},
        {"thermal_branches", json::array({{{"key", "h"}, {"type", "heat_generation"}, {"source", "a"},
                                           {"target", "b"}, {"heat_generation", {{"$series", 0}}}}})}};
    const auto table = input_series::load(cfg, jsonPath);
    std::ostringstream logs;
    const auto nodes = parseNodes(cfg, logs, 1, table);
    const auto branches = parseThermalBranches(cfg, logs, 1, table);
    const auto copy = nodes;
    const double* data = nodes[0].t.begin();
    expectTrue(nodes[1].t.begin() == data && nodes[0].c.begin() == data && copy[0].t.begin() == data &&
                   branches[0].heat_generation.begin() == data, "references share one array");
    expectTrue(nodes[0].current_t == 2.0 && branches[0].current_heat_generation == 2.0, "current values");

    cfg["nodes"][0]["c"] = {{"$series", 1}};
    bool rejected = false;
    try {
        (void)parseNodes(cfg, logs, 0, input_series::load(cfg, jsonPath));
    } catch (const std::runtime_error& e) {
        rejected = std::string(e.what()).find("nodes[0].c must be finite and >= 0") != std::string::npos;
    }
    expectTrue(rejected, "range checks also apply to shared series");
}

void testAppReportsLoadError(const fs::path& base) {
    json cfg = {
        {"simulation", simulationBlock(1, false, false)},
        {"nodes", json::array({{{"key", "a"}, {"type", "normal"}, {"t", {{"$series", 0}}}}})},
        {"ventilation_branches", json::array()},
        {"thermal_branches", json::array()},
        {"input_series", {{"format", input_series::kFormat}, {"version", 1}, {"dtype", "float64"},
                          {"byte_order", "little"}, {"values", 1}, {"arrays", {{0, 1}}}}},
    };
    const fs::path in = base / "load_error.json";
    const fs::path out = base / "load_error_out.json";
    writeText(in, cfg.dump());
    (void)runVtsimnxSolverApp(in.c_str(), out.c_str());
    const json result = json::parse(readAll(out));
    expectTrue(result.value("status", "") == "error" &&
                   result.value("error", "").find("cannot open series file") != std::string::npos,
               "missing series file surfaces as a load error");
    expectTrue(!result.contains("index") && result.at("timings").at(0).at("name") == "load_input",
               "failed input load keeps timings without an unverified index");
}

} // namespace

int main() {
    const fs::path base = fs::temp_directory_path() / ("vtsimnx_input_series_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base);

    testLoad(base);
    testParsersShareSeries(base);
    testAppReportsLoadError(base);
    testEndToEnd(base);

    fs::remove_all(base, ec);
    if (g_failures == 0) {
        std::cout << "[OK] all tests passed\n";
        return 0;
    }
    std::cerr << "[NG] failures=" << g_failures << "\n";
    return 1;
}
