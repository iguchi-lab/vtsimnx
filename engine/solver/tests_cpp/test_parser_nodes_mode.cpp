#include "parser/nodes_parser.h"
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <iostream>
#include <string>

using nlohmann::json;

static void expect(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

int main() {
    {
        // numeric scalar
        json cfg;
        cfg["verbosity"] = 0;
        cfg["nodes"] = json::array({
            {{"key","LD"}, {"type","aircon"}, {"mode", 1}, {"pre_temp", 20.0}},
        });
        std::ostringstream logs;
        auto nodes = parseNodes(cfg, logs, 0);
        expect(nodes.size() == 1, "nodes size should be 1");
        expect(nodes[0].current_mode == AirconRequestedMode::Heating, "mode 1 should map to HEATING");
        nodes[0].current_mode = AirconRequestedMode::Off;
        nodes[0].updateForTimestep(5);
        expect(nodes[0].current_mode == AirconRequestedMode::Heating, "scalar command must persist");
    }
    {
        // numeric array
        json cfg;
        cfg["verbosity"] = 0;
        cfg["nodes"] = json::array({
            {{"key","LD"}, {"type","aircon"}, {"mode", json::array({0,1,2,3})}, {"pre_temp", 20.0}},
        });
        std::ostringstream logs;
        auto nodes = parseNodes(cfg, logs, 2);
        expect(nodes.size() == 1, "nodes size should be 1");
        expect(nodes[0].current_mode == AirconRequestedMode::Cooling, "mode[2] should map to COOLING");
    }
    {
        // mixed array
        json cfg;
        cfg["verbosity"] = 0;
        cfg["nodes"] = json::array({
            {{"key","LD"}, {"type","aircon"}, {"mode", json::array({"OFF", 3})}, {"pre_temp", 20.0}},
        });
        std::ostringstream logs;
        auto nodes = parseNodes(cfg, logs, 1);
        expect(nodes[0].current_mode == AirconRequestedMode::Auto, "mixed mode should parse");
        nodes[0].current_mode = AirconRequestedMode::Heating;
        nodes[0].updateForTimestep(2);
        expect(nodes[0].current_mode == AirconRequestedMode::Auto, "short schedule must hold its last command");
    }
    {
        // invalid code
        json cfg;
        cfg["verbosity"] = 0;
        cfg["nodes"] = json::array({
            {{"key","LD"}, {"type","aircon"}, {"mode", 9}, {"pre_temp", 20.0}},
        });
        std::ostringstream logs;
        bool threw = false;
        try {
            (void)parseNodes(cfg, logs, 0);
        } catch (...) {
            threw = true;
        }
        expect(threw, "invalid mode should throw");
    }
    {
        // aircon calc_x=true は吹出湿度境界のため false へ強制
        json cfg;
        cfg["verbosity"] = 0;
        cfg["nodes"] = json::array({
            {{"key", "ROOM"}, {"type", "normal"}, {"calc_x", true}, {"t", 25.0}},
            {{"key", "AC"}, {"type", "aircon"}, {"set_node", "ROOM"}, {"calc_x", true}, {"mode", 2}, {"pre_temp", 20.0}},
        });
        std::ostringstream logs;
        auto nodes = parseNodes(cfg, logs, 0);
        expect(nodes.size() == 2, "nodes size should be 2");
        bool foundAc = false;
        for (const auto& n : nodes) {
            if (n.key != "AC") continue;
            foundAc = true;
            expect(!n.calc_x, "aircon calc_x must be forced false");
        }
        expect(foundAc, "AC node missing");
    }
    {
        json cfg;
        cfg["verbosity"] = 0;
        cfg["nodes"] = json::array({
            {{"key", "LD"}, {"type", "aircon"}, {"mode", 1}},
        });
        std::ostringstream logs;
        bool threw = false;
        try {
            (void)parseNodes(cfg, logs, 0);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("pre_temp") != std::string::npos;
        }
        expect(threw, "aircon without pre_temp should throw");
    }
    {
        json cfg;
        cfg["verbosity"] = 0;
        cfg["nodes"] = json::array({
            {{"key", "LD"}, {"type", "aircon"}, {"mode", "HEATNG"}, {"pre_temp", 20.0}},
        });
        std::ostringstream logs;
        bool threw = false;
        try {
            (void)parseNodes(cfg, logs, 0);
        } catch (...) {
            threw = true;
        }
        expect(threw, "invalid mode string should throw");
    }
    {
        json cfg;
        cfg["verbosity"] = 0;
        cfg["nodes"] = json::array({
            {{"key", "LD"}, {"type", "aircon"}, {"mode", 1}, {"pre_temp", 20.0},
             {"control_mode", "bogus_mode"}},
        });
        std::ostringstream logs;
        bool threw = false;
        try {
            (void)parseNodes(cfg, logs, 0);
        } catch (...) {
            threw = true;
        }
        expect(threw, "invalid control_mode should throw");
    }
    {
        json cfg;
        cfg["verbosity"] = 0;
        cfg["simulation"] = {{"calc_flag", {{"p", true}, {"t", true}, {"x", true}, {"c", false}}}};
        cfg["nodes"] = json::array({
            {{"key", "LD"},
             {"type", "aircon"},
             {"mode", "HEATING"},
             {"pre_temp", 20.0},
             {"pre_rh", 50.0},
             {"control_mode", "humidity_priority"}},
        });
        std::ostringstream logs;
        auto nodes = parseNodes(cfg, logs, 0);
        expect(nodes[0].control_mode == AirconControlMode::HumidityPriority, "control_mode round-trip");
        expect(std::string(toWireString(nodes[0].control_mode)) == "humidity_priority",
               "control_mode wire string");
        expect(nodes[0].current_mode == AirconRequestedMode::Heating, "mode wire string");
        expect(std::string(toWireString(nodes[0].current_mode)) == "HEATING", "requested mode wire");
    }

    std::cout << "OK\n";
    return 0;
}


