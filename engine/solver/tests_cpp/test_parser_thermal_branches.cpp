#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include <nlohmann/json.hpp>

#include "parser/branches_parser.h"

namespace {

int g_failures = 0;

void fail(const std::string& msg) {
    ++g_failures;
    std::cerr << "[FAIL] " << msg << "\n";
}

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) fail(msg);
}

} // namespace

int main() {
    using nlohmann::json;
    std::ostringstream logs;
    const json rc = {{"key", "A->B"}, {"source", "A"}, {"target", "B"},
                     {"type", "conductance"}, {"conductance", 5.0}, {"area", 10.0}};
    auto parse = [&](const json& branch) {
        return parseThermalBranches({{"thermal_branches", json::array({branch})}}, logs, 0);
    };
    const auto branches = parse(rc);
    expectTrue(branches.size() == 1 && branches[0].conductance == 5.0 && branches[0].area == 10.0,
               "preserve RC conductance and area");
    auto reject = [&](const json& branch, const std::string& reason) {
        try {
            (void)parse(branch);
            fail("accepted invalid branch: " + reason);
        } catch (const std::runtime_error& e) {
            expectTrue(std::string(e.what()).find(reason) != std::string::npos, reason);
        }
    };
    auto invalid = rc;
    invalid.erase("source");
    reject(invalid, "source is required");
    invalid["source"] = 1;
    reject(invalid, "source must be string");
    invalid = rc;
    invalid["comment"] = nullptr;
    reject(invalid, "comment must be string");
    invalid = rc;
    invalid["area"] = false;
    reject(invalid, "area must be number");
    for (const char* key : {"type", "response", "resp_a_src", "resp_b_src", "resp_c_src",
                            "resp_a_tgt", "resp_b_tgt", "resp_c_tgt"}) {
        auto old = rc;
        if (std::string(key) == "type") old[key] = "response_conduction";
        else old[key] = json::array({5.0});
        try {
            (void)parse(old);
            fail(std::string("accepted retired field: ") + key);
        } catch (const std::runtime_error& e) {
            expectTrue(std::string(e.what()).find("RC conductance") != std::string::npos,
                       "give RC migration guidance");
        }
    }

    if (g_failures == 0) {
        std::cout << "[OK] all tests passed\n";
        return 0;
    }
    std::cerr << "[NG] failures=" << g_failures << "\n";
    return 1;
}


