// 畳数別ルームエアコン（catalog_2026.csv）の JIS 条件 COP を、カタログ値・RAC・CRIEPI で並べて固定する（issue #147）。
// 数値の正本は docs/records/validation/room_ac_catalog_cop_2026-12-14.json。
// VTSIMNX_WRITE_ROOM_AC_COP_RECORD=<path> を与えると、比較せずに JSON を書き出す。
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "acmodel/acmodel.h"
#include "../archenv/include/archenv.h"

namespace {

int g_failures = 0;

void fail(const std::string& msg) {
    ++g_failures;
    std::cerr << "[FAIL] " << msg << "\n";
}

void expectNear(double actual, double expected, double tol, const std::string& msg) {
    if (!std::isfinite(actual) || !std::isfinite(expected) || std::abs(actual - expected) > tol) {
        std::ostringstream oss;
        oss << msg << " (actual=" << actual << ", expected=" << expected << ", tol=" << tol << ")";
        fail(oss.str());
    }
}

using CsvRow = std::map<std::string, std::string>;

std::vector<std::string> splitCsvLine(const std::string& line) {
    std::vector<std::string> out;
    std::string cell;
    std::stringstream ss(line);
    while (std::getline(ss, cell, ',')) out.push_back(cell);
    if (!line.empty() && line.back() == ',') out.push_back("");
    return out;
}

std::vector<CsvRow> readCatalog(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open catalog: " + path);
    std::string line;
    std::getline(in, line);
    const std::vector<std::string> header = splitCsvLine(line);
    std::vector<CsvRow> rows;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const std::vector<std::string> cells = splitCsvLine(line);
        CsvRow row;
        for (size_t i = 0; i < header.size(); ++i) row[header[i]] = i < cells.size() ? cells[i] : "";
        rows.push_back(row);
    }
    return rows;
}

double round4(double v) { return std::round(v * 1.0e4) / 1.0e4; }

}  // namespace

int main() {
    using namespace acmodel;
    setLogger(nullptr);

    const std::vector<CsvRow> rows = readCatalog(ROOM_AC_CATALOG_CSV_PATH);
    if (rows.size() != 18) fail("catalog row count is " + std::to_string(rows.size()) + ", expected 18");

    const char* const modes[] = {"cooling", "heating"};
    const char* const catalogPoints[] = {"min", "rtd", "max"};
    const char* const evalPoints[] = {"min", "mid", "rtd", "max"};

    nlohmann::json units = nlohmann::json::array();
    for (const CsvRow& row : rows) {
        const auto num = [&](const std::string& key) { return std::stod(row.at(key)); };
        const std::string id = row.at("model_id");

        nlohmann::json racSpec, criepiSpec;
        for (const char* mode : modes) {
            for (const char* p : catalogPoints) {
                const double q = num(std::string(mode) + "_capacity_" + p + "_kw");
                const double pw = num(std::string(mode) + "_power_" + p + "_w") / 1000.0;
                criepiSpec["Q"][mode][p] = q;
                criepiSpec["P"][mode][p] = pw;
                if (std::string(p) != "min") {
                    racSpec["Q"][mode][p] = q;
                    racSpec["P"][mode][p] = pw;
                }
            }
        }
        racSpec["dualcompressor"] = false;

        const bool hasAirflow = !row.at("cooling_inner_m3h").empty();
        if (hasAirflow) {
            for (const char* mode : modes) {
                criepiSpec["V_inner"][mode]["rtd"] = num(std::string(mode) + "_inner_m3h") / 3600.0;
                criepiSpec["V_outer"][mode]["rtd"] = num(std::string(mode) + "_outer_m3h") / 3600.0;
            }
        }

        const std::unique_ptr<AirconSpec> rac = AirconModelFactory::createModel("RAC", racSpec);
        const std::unique_ptr<AirconSpec> criepi =
            hasAirflow ? AirconModelFactory::createModel("CRIEPI", criepiSpec) : nullptr;

        for (const char* mode : modes) {
            const bool cooling = std::string(mode) == "cooling";
            const auto jisInput = [&](double qKw) {
                InputData in{};
                in.T_in = cooling ? archenv::jis::T_C_IN : archenv::jis::T_H_IN;
                in.T_ex = cooling ? archenv::jis::T_C_EX : archenv::jis::T_H_EX;
                in.X_in = cooling ? archenv::jis::X_C_IN : archenv::jis::X_H_IN;
                in.X_ex = cooling ? archenv::jis::X_C_EX : archenv::jis::X_H_EX;
                in.Q = qKw * 1000.0;
                in.Q_S = qKw * 1000.0;
                in.Q_L = 0.0;
                if (hasAirflow) {
                    in.V_inner = criepiSpec["V_inner"][mode]["rtd"].get<double>();
                    in.V_outer = criepiSpec["V_outer"][mode]["rtd"].get<double>();
                }
                return in;
            };

            std::map<std::string, double> q;
            for (const char* p : catalogPoints) q[p] = criepiSpec["Q"][mode][p].get<double>();
            q["mid"] = 0.5 * (q["min"] + q["rtd"]);

            nlohmann::json unit = {{"model_id", id}, {"mode", mode}};
            for (const char* p : evalPoints) unit["Q_kw"][p] = round4(q[p]);
            for (const char* p : catalogPoints) {
                unit["catalog_cop"][p] = round4(q[p] / criepiSpec["P"][mode][p].get<double>());
            }
            for (const char* p : evalPoints) {
                const COPResult out = rac->estimateCOP(mode, jisInput(q[p]));
                if (!out.valid) fail("RAC invalid (" + id + ", " + mode + ", " + p + ")");
                unit["rac_cop"][p] = round4(out.COP);
            }
            unit["criepi_cop"] = nullptr;
            if (criepi) {
                for (const char* p : evalPoints) {
                    const COPResult out = criepi->estimateCOP(mode, jisInput(q[p]));
                    if (!out.valid) fail("CRIEPI invalid (" + id + ", " + mode + ", " + p + ")");
                    unit["criepi_cop"][p] = round4(out.COP);
                }
                // 同定に使った3点なので一致は構成上の性質であり、実機の検証ではない。
                for (const char* p : catalogPoints) {
                    const double cat = unit["catalog_cop"][p].get<double>();
                    expectNear(unit["criepi_cop"][p].get<double>(), cat, 0.01 * cat,
                               "CRIEPI reproduces catalog COP within 1% (" + id + ", " + mode + ", " + p + ")");
                }
            }

            // Q.max では RAC 内部の最大出力で処理負荷が頭打ちになり、それ以上の入力で電力が増えない。
            const double pAtMax = rac->estimateCOP(mode, jisInput(q["max"])).power;
            const double pAbove = rac->estimateCOP(mode, jisInput(1.05 * q["max"])).power;
            expectNear(pAbove, pAtMax, 1.0e-9, "RAC power saturates at Q.max (" + id + ", " + mode + ")");

            units.push_back(unit);
        }
    }

    nlohmann::json computed = {
        {"issue", 147},
        {"source", "vtsimnx/models/room_ac/catalog_2026.csv"},
        {"conditions",
         "JIS rating conditions (cooling 27C/35C, X_in 0.0105, X_ex 0.0205; heating 20C/7C, X_in 0.0076, X_ex 0.0052); "
         "Q_S=Q, Q_L=0; CRIEPI V_inner/V_outer = catalog rtd airflow; mid = (Q.min + Q.rtd) / 2; "
         "RAC uses Q.rtd/Q.max/P.rtd/P.max with dualcompressor=false"},
        {"generator", "engine/solver/tests_cpp/test_room_ac_catalog_cop.cpp"},
        {"units", units},
    };

    if (const char* outPath = std::getenv("VTSIMNX_WRITE_ROOM_AC_COP_RECORD")) {
        std::ofstream out(outPath);
        out << computed.dump(2) << "\n";
        std::cout << "[OK] wrote " << outPath << "\n";
        return g_failures == 0 ? 0 : 1;
    }

    std::ifstream recordStream(ROOM_AC_COP_RECORD_JSON_PATH);
    if (!recordStream) {
        fail(std::string("cannot open record: ") + ROOM_AC_COP_RECORD_JSON_PATH);
    } else {
        const nlohmann::json record = nlohmann::json::parse(recordStream);
        const nlohmann::json& expectedUnits = record.at("units");
        if (expectedUnits.size() != units.size()) fail("record unit count differs from computed");
        for (size_t i = 0; i < std::min(expectedUnits.size(), units.size()); ++i) {
            const nlohmann::json& e = expectedUnits[i];
            const nlohmann::json& a = units[i];
            const std::string tag = a["model_id"].get<std::string>() + ", " + a["mode"].get<std::string>();
            if (e.at("model_id") != a["model_id"] || e.at("mode") != a["mode"]) {
                fail("record order differs at " + tag);
                continue;
            }
            for (const char* p : catalogPoints) {
                expectNear(a["catalog_cop"][p].get<double>(), e.at("catalog_cop").at(p).get<double>(), 1.0e-4,
                           "catalog COP (" + tag + ", " + p + ")");
            }
            for (const char* p : evalPoints) {
                expectNear(a["rac_cop"][p].get<double>(), e.at("rac_cop").at(p).get<double>(), 2.0e-3,
                           "RAC COP (" + tag + ", " + p + ")");
            }
            if (e.at("criepi_cop").is_null() != a["criepi_cop"].is_null()) {
                fail("CRIEPI availability differs (" + tag + ")");
            } else if (!a["criepi_cop"].is_null()) {
                // CRIEPI は反復を含むので、ビルド条件による差を相対 1% まで許す。
                for (const char* p : evalPoints) {
                    const double expected = e.at("criepi_cop").at(p).get<double>();
                    expectNear(a["criepi_cop"][p].get<double>(), expected, 0.01 * expected,
                               "CRIEPI COP (" + tag + ", " + p + ")");
                }
            }
        }
    }

    if (g_failures == 0) {
        std::cout << "[OK] all tests passed\n";
        return 0;
    }
    std::cerr << "[NG] failures=" << g_failures << "\n";
    return 1;
}
