#include <iostream>
#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "parser/nodes_parser.h"

namespace {

int g_failures = 0;

void fail(const std::string& msg) {
    ++g_failures;
    std::cerr << "[FAIL] " << msg << "\n";
}

template <class Fn>
void expectThrows(Fn fn, const std::string& msg) {
    try {
        fn();
        fail(msg + " (expected throw)");
    } catch (const std::exception&) {
        // ok
    }
}

} // namespace

int main() {
    using nlohmann::json;

    {
        json cfg = {{"nodes", json::array({{{"key", "A"}, {"type", "normal"}, {"v", -1.0}}})}};
        std::ostringstream logs;
        expectThrows([&]() { (void)parseNodes(cfg, logs, 0); }, "negative volume");
        cfg["nodes"][0]["v"] = 0.;
        if (parseNodes(cfg, logs, 0).at(0).v != 0.) fail("zero volume is allowed");
    }
    {
        json cfg = {{"simulation", {{"index", {{"timestep", 3600}}}}},
                    {"nodes", json::array({{{"key", "AC"}, {"type", "aircon"},
                                           {"mode", "HEATING"}, {"pre_temp", 20.0}}})}};
        std::ostringstream logs;
        auto& node = cfg["nodes"][0];
        node["min_on_timesteps"] = 4294967297ULL;
        expectThrows([&]() { (void)parseNodes(cfg, logs, 0); }, "oversized duration steps");
        node.erase("min_on_timesteps");
        node["min_on_seconds"] = 1e20;
        expectThrows([&]() { (void)parseNodes(cfg, logs, 0); }, "oversized duration seconds");
        node["min_on_seconds"] = 3601.;
        if (parseNodes(cfg, logs, 0).at(0).min_on_timesteps != 2U) fail("duration rounds up");
    }

    // key 必須
    {
        json cfg;
        cfg["simulation"] = {{"log", {{"verbosity", 0}}}};
        cfg["nodes"] = json::array({
            {{"type", "normal"}, {"t", 20.0}},
        });
        std::ostringstream logs;
        expectThrows([&]() { (void)parseNodes(cfg, logs, 0); }, "nodes missing key should throw");
    }

    // type 必須
    {
        json cfg;
        cfg["simulation"] = {{"log", {{"verbosity", 0}}}};
        cfg["nodes"] = json::array({
            {{"key", "A"}, {"t", 20.0}},
        });
        std::ostringstream logs;
        expectThrows([&]() { (void)parseNodes(cfg, logs, 0); }, "nodes missing type should throw");
    }

    // ノードキー重複
    {
        json cfg;
        cfg["simulation"] = {{"log", {{"verbosity", 0}}}};
        cfg["nodes"] = json::array({
            {{"key", "A"}, {"type", "normal"}, {"t", 20.0}},
            {{"key", "A"}, {"type", "normal"}, {"t", 21.0}},
        });
        std::ostringstream logs;
        expectThrows([&]() { (void)parseNodes(cfg, logs, 0); }, "duplicate node key should throw");
    }

    // 空キー
    {
        json cfg;
        cfg["simulation"] = {{"log", {{"verbosity", 0}}}};
        cfg["nodes"] = json::array({
            {{"key", ""}, {"type", "normal"}, {"t", 20.0}},
        });
        std::ostringstream logs;
        expectThrows([&]() { (void)parseNodes(cfg, logs, 0); }, "empty node key should throw");
    }

    // 参照ノード欠落
    {
        json cfg;
        cfg["simulation"] = {{"log", {{"verbosity", 0}}}};
        cfg["nodes"] = json::array({
            {{"key", "AC"}, {"type", "aircon"}, {"set_node", "MISSING"}, {"t", 20.0}, {"pre_temp", 20.0}},
        });
        std::ostringstream logs;
        expectThrows([&]() { (void)parseNodes(cfg, logs, 0); }, "missing set_node should throw");
    }

    // 負の濃度初期値
    {
        json cfg;
        cfg["simulation"] = {{"log", {{"verbosity", 0}}}};
        cfg["nodes"] = json::array({
            {{"key", "A"}, {"type", "normal"}, {"c", -1.0}},
        });
        std::ostringstream logs;
        expectThrows([&]() { (void)parseNodes(cfg, logs, 0); }, "negative c should throw");
    }

    // 未知数の状態量 x / w / c は初期値。時刻で変わる配列は拒否し、一定の配列は初期値に畳む。
    // 配列を残すと updateForTimestep が各時刻に前の解を上書きする。
    {
        json cfg;
        cfg["simulation"] = {{"log", {{"verbosity", 0}}}};
        cfg["nodes"] = json::array({
            {{"key", "R"}, {"type", "normal"}, {"calc_c", true}, {"c", json::array({0.0, 1.0})}},
        });
        std::ostringstream logs;
        expectThrows([&]() { (void)parseNodes(cfg, logs, 0); }, "time-varying c on calc_c node should throw");
    }
    {
        json cfg;
        cfg["simulation"] = {{"log", {{"verbosity", 0}}}};
        cfg["nodes"] = json::array({
            {{"key", "R"}, {"type", "normal"}, {"calc_x", true}, {"x", json::array({0.006, 0.007})}},
        });
        std::ostringstream logs;
        expectThrows([&]() { (void)parseNodes(cfg, logs, 0); }, "time-varying x on calc_x node should throw");
    }
    {
        json cfg;
        cfg["simulation"] = {{"log", {{"verbosity", 0}}}};
        cfg["nodes"] = json::array({
            {{"key", "R"}, {"type", "normal"}, {"calc_x", true}, {"calc_c", true},
             {"x", json::array({0.006, 0.006, 0.006})}, {"c", json::array({5.0, 5.0})}},
            {{"key", "O"}, {"type", "normal"}, {"x", json::array({0.010, 0.012})}, {"c", json::array({1.0, 2.0})}},
        });
        std::ostringstream logs;
        try {
            auto nodes = parseNodes(cfg, logs, 0);
            const auto& r = nodes.at(0);
            if (!(r.x.empty() && r.c.empty() && r.current_x == 0.006 && r.current_c == 5.0))
                fail("constant state series on unknown node should collapse to the initial value");
            auto copy = r;
            copy.current_x = 0.009;
            copy.current_c = 7.0;
            copy.updateForTimestep(1);
            if (!(copy.current_x == 0.009 && copy.current_c == 7.0))
                fail("updateForTimestep must keep the solved state of an unknown node");
            const auto& o = nodes.at(1);
            if (!(o.x.size() == 2 && o.c.size() == 2))
                fail("boundary node keeps its time series");
        } catch (const std::exception& e) {
            fail(std::string("constant state series should parse: ") + e.what());
        }
    }

    if (g_failures == 0) {
        std::cout << "[OK] all tests passed\n";
        return 0;
    }
    std::cerr << "[NG] failures=" << g_failures << "\n";
    return 1;
}


