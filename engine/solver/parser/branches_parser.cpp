#include "branches_parser.h"
#include "parser_utils.h"
#include "utils/utils.h"
#include <set>
#include <stdexcept>
#include <string>
#include <sstream>
#include <cmath>

using nlohmann::json;

namespace {

static inline std::string requireStringAndGet(const json& obj,
                                              const char* key,
                                              const std::string& prefix) {
    parser_utils::requireString(obj, key, prefix);
    return obj[key].get<std::string>();
}

static inline void parseEnableField(const json& obj,
                                   std::vector<bool>& storage,
                                   bool& current,
                                   long timestep,
                                   const std::string& prefix) {
    const std::string path = parser_utils::makePath(prefix, "enable");
    if (!obj.contains("enable")) {
        current = true;
        return;
    }
    const auto& ej = obj["enable"];
    if (ej.is_array()) {
        storage.clear();
        storage.reserve(ej.size());
        for (const auto& value : ej) {
            if (!value.is_boolean())
                throw std::runtime_error(path + " must be boolean or array<boolean>");
            storage.push_back(value.get<bool>());
        }
        current = parser_utils::valueOrLast(storage, timestep < 0 ? 0u : static_cast<size_t>(timestep), true);
        return;
    }
    if (ej.is_boolean()) {
        current = ej.get<bool>();
        return;
    }
    throw std::runtime_error(path + " must be boolean or array<boolean>");
}

static inline bool hasPositiveNumber(const json& obj, const char* key) {
    if (!obj.contains(key) || !obj[key].is_number()) return false;
    return obj[key].get<double>() > 0.0;
}

static inline void requirePositiveNumber(const json& obj,
                                        const char* key,
                                        const std::string& prefix) {
    const std::string path = parser_utils::makePath(prefix, key);
    if (!obj.contains(key) || !obj[key].is_number()) {
        throw std::runtime_error(path + " is required and must be a positive number");
    }
    if (!(obj[key].get<double>() > 0.0)) {
        throw std::runtime_error(path + " must be > 0");
    }
}

static inline void requireFiniteNumber(const json& obj,
                                       const char* key,
                                       const std::string& prefix) {
    const std::string path = parser_utils::makePath(prefix, key);
    if (!obj.contains(key) || !obj[key].is_number()) {
        throw std::runtime_error(path + " is required and must be a number");
    }
    const double v = obj[key].get<double>();
    if (!std::isfinite(v)) {
        throw std::runtime_error(path + " must be finite");
    }
}

static inline void validateVentilationBranchTypeParams(const json& branchJson,
                                                      const EdgeProperties& branch,
                                                      const std::string& prefix) {
    const std::string& type = branch.type;
    if (type == "simple_opening") {
        requirePositiveNumber(branchJson, "alpha", prefix);
        requirePositiveNumber(branchJson, "area", prefix);
        return;
    }
    if (type == "gap") {
        requirePositiveNumber(branchJson, "a", prefix);
        requireFiniteNumber(branchJson, "n", prefix);
        if (!(branch.n > 0.0)) {
            throw std::runtime_error(parser_utils::makePath(prefix, "n") + " must be > 0");
        }
        return;
    }
    if (type == "fan") {
        for (const char* key : {"p_max", "p1", "q_max", "q1"})
            requireFiniteNumber(branchJson, key, prefix);
        if (!(branch.p_max > 0.0)) {
            throw std::runtime_error(prefix + ": fan p_max must be > 0");
        }
        if (!(branch.q_max >= 0.0) || !(branch.q1 >= 0.0)) {
            throw std::runtime_error(prefix + ": fan q_max/q1 must be >= 0");
        }
        if (!(branch.p1 >= 0.0 && branch.p1 <= branch.p_max)) {
            throw std::runtime_error(prefix + ": fan requires 0 <= p1 <= p_max");
        }
        if (!(branch.q1 <= branch.q_max)) {
            throw std::runtime_error(prefix + ": fan requires 0 <= q1 <= q_max");
        }
        return;
    }
    if (type == "fixed_flow") {
        if (!branchJson.contains("vol")) {
            throw std::runtime_error(prefix + ".vol is required for type=fixed_flow");
        }
        return;
    }
    if (type == "pressure_loss") {
        requirePositiveNumber(branchJson, "area", prefix);
        const bool hasK = branch.k_total > 0.;
        // A missing length is distinct from an explicit zero. The legacy
        // lambda key is accepted even when friction_factor is also present.
        const bool hasFriction = branch.friction_factor > 0. || hasPositiveNumber(branchJson, "lambda");
        const bool hasGeometry = branchJson.contains("length") && branch.length >= 0. && branch.diameter > 0.;
        if (!hasK && !(hasFriction && hasGeometry))
            throw std::runtime_error(
                prefix + ": pressure_loss requires positive k_total, or "
                "friction_factor/lambda with length>=0 and positive diameter");
        if (branch.length < 0.)
            throw std::runtime_error(parser_utils::makePath(prefix, "length") + " must be >= 0");
        return;
    }
    throw std::runtime_error(prefix + ".type is unknown: \"" + type + "\"");
}

void readVentilationFields(const json& branchJson, EdgeProperties& branch, const std::string& branchPrefix) {
    auto number = [&](const char* key, double& dest) {
        dest = parser_utils::getNumberIfPresent(branchJson, key, branchPrefix, dest);
    };
    number("alpha", branch.alpha);
    number("area", branch.area);
    number("a", branch.a);
    number("n", branch.n);
    number("eta", branch.eta);
    number("p_max", branch.p_max);
    number("p1", branch.p1);
    number("q_max", branch.q_max);
    number("q1", branch.q1);
    number("k_total", branch.k_total);
    number("friction_factor", branch.friction_factor);
    number("length", branch.length);
    number("diameter", branch.diameter);
    number("zeta_total", branch.zeta_total);
    if (branchJson.contains("friction_factor"))
        parser_utils::checkNumberIfPresent(branchJson, "lambda", branchPrefix);
    else
        number("lambda", branch.friction_factor);
    number("h_from", branch.h_from);
    number("h_to", branch.h_to);
    if (!std::isfinite(branch.eta) || branch.eta < 0.0 || branch.eta > 1.0)
        throw std::runtime_error(branchPrefix + ".eta must be finite and in [0, 1]");
    if (branch.type == "fan") {
        branch.fan_curve_rated = true;
        branch.p_max_rated = branch.p_max;
        branch.p1_rated = branch.p1;
        branch.q_max_rated = branch.q_max;
        branch.q1_rated = branch.q1;
    }
}

void readThermalFields(const json& branchJson, EdgeProperties& branch, const std::string& branchPrefix) {
    branch.conductance = parser_utils::getNumberIfPresent(branchJson, "conductance", branchPrefix, 0.);
    branch.moisture_conductance = parser_utils::getNumberIfPresent(branchJson, "moisture_conductance", branchPrefix, 0.);
    branch.area = parser_utils::getNumberIfPresent(branchJson, "area", branchPrefix, 0.);
    parser_utils::checkStringIfPresent(branchJson, "moisture_transfer_type", branchPrefix);
    if (branchJson.contains("moisture_transfer_type")) {
        branch.moisture_transfer_type = branchJson["moisture_transfer_type"].get<std::string>();
        if (branch.moisture_transfer_type != "phase_change" &&
            branch.moisture_transfer_type != "vapor_diffusion" &&
            branch.moisture_transfer_type != "liquid_transport" &&
            branch.moisture_transfer_type != "sorption") {
            throw std::runtime_error(
                "Invalid 'moisture_transfer_type' (phase_change|vapor_diffusion|"
                "liquid_transport|sorption) at " +
                branchPrefix);
        }
    } else if (branch.moisture_conductance > 0.0) {
        branch.moisture_transfer_type = "phase_change";
    }
}

struct BranchSeries {
    const json& fields;
    const std::string& prefix;
    size_t timestep;
    const input_series::SeriesTable& series;

    bool read(const char* key, TimeSeries& storage, double& current) const {
        const auto it = fields.find(key);
        if (it == fields.end()) return false;
        current = parser_utils::readScalarOrSeries(*it, storage, timestep, 0., prefix + "." + key, series);
        return true;
    }
};

void readVentilationSeries(const BranchSeries& input, EdgeProperties& branch) {
    const auto& branchJson = input.fields;
    const auto& branchPrefix = input.prefix;
    branch.has_prescribed_vol = input.read("vol", branch.vol, branch.current_vol);
    // Keep a scalar flow as a one-element series for fixed-flow detection.
    if (branch.has_prescribed_vol && branch.vol.empty()) branch.vol = {branch.current_vol};
    input.read("humidity_generation", branch.humidity_generation, branch.current_humidity_generation);
    if (branchJson.contains("humidity_source_type")) {
        if (!branchJson["humidity_source_type"].is_string()) {
            throw std::runtime_error(branchPrefix +
                                     ".humidity_source_type must be a string");
        }
        const std::string st = branchJson["humidity_source_type"].get<std::string>();
        if (st != "vapor_injection" && st != "room_evaporation" && st != "external_source") {
            throw std::runtime_error(
                branchPrefix +
                ".humidity_source_type must be vapor_injection|room_evaporation|external_source");
        }
        branch.humidity_source_type = st;
    }
    if (input.read("dust_generation", branch.dust_generation, branch.current_dust_generation)) {
        auto checkDust = [&](double g) {
            if (!std::isfinite(g) || g < 0.0) {
                throw std::runtime_error(branchPrefix +
                                         ".dust_generation must be finite and >= 0");
            }
        };
        checkDust(branch.current_dust_generation);
        for (double g : branch.dust_generation) checkDust(g);
    }
}

bool hasRemovedResponse(const json& fields, const std::string& type) {
    if (type == "response_conduction") return true;
    for (auto key : {"response", "resp_a_src", "resp_b_src", "resp_c_src",
                     "resp_a_tgt", "resp_b_tgt", "resp_c_tgt"})
        if (fields.contains(key)) return true;
    return false;
}

enum class BranchKind { Ventilation, Thermal };

std::vector<EdgeProperties> parseBranches(const json& config, std::ostream& logs, long timestep,
                                         const input_series::SeriesTable& series, BranchKind kind) {
    const bool thermal = kind == BranchKind::Thermal;
    const std::string field = thermal ? "thermal_branches" : "ventilation_branches";
    const std::string label = thermal ? "熱ブランチ" : "換気ブランチ";
    const auto entries = config.find(field);
    if (entries == config.end() || !entries->is_array()) {
        writeLog(logs, "  [WARN] " + field + " 配列が見つかりません。");
        return {};
    }

    const int verbosity = parser_utils::readVerbosity(config);
    std::set<std::string> seenKeys;
    std::vector<EdgeProperties> branches;
    branches.reserve(entries->size());
    for (const auto& branchJson : *entries) {
        const std::string branchPrefix = field + "[" + std::to_string(branches.size()) + "]";
        EdgeProperties branch{};
        branch.key = requireStringAndGet(branchJson, "key", branchPrefix);
        branch.type = requireStringAndGet(branchJson, "type", branchPrefix);
        if (thermal && hasRemovedResponse(branchJson, branch.type)) {
            throw std::runtime_error(branchPrefix + ": response_conduction was removed. "
                                     "Use RC conductance and capacity branches instead.");
        }

        parser_utils::registerKey(seenKeys, branch.key, field, "ブランチ");
        branch.unique_id = branch.key;
        branch.subtype = parser_utils::getStringIfPresent(branchJson, "subtype", branchPrefix);
        branch.comment = parser_utils::getStringIfPresent(branchJson, "comment", branchPrefix);
        branch.source = requireStringAndGet(branchJson, "source", branchPrefix);
        branch.target = requireStringAndGet(branchJson, "target", branchPrefix);
        const BranchSeries input{branchJson, branchPrefix, static_cast<size_t>(timestep), series};
        if (thermal) {
            readThermalFields(branchJson, branch, branchPrefix);
            input.read("heat_generation", branch.heat_generation, branch.current_heat_generation);
        } else {
            readVentilationFields(branchJson, branch, branchPrefix);
            readVentilationSeries(input, branch);
        }
        parseEnableField(branchJson, branch.enabled, branch.current_enabled, timestep, branchPrefix);
        if (!thermal) validateVentilationBranchTypeParams(branchJson, branch, branchPrefix);
        branches.push_back(std::move(branch));
        if (verbosity >= 2) {
            std::ostringstream oss;
            oss << "    " << label << ": " << branches.back().key << " (タイプ: " << branches.back().type << ") ("
                << branches.size() << "/" << entries->size() << ")";
            writeLog(logs, oss.str());
        }
    }
    writeLog(logs, "  全ての" + label + "を読み込みました: " + std::to_string(branches.size()) + "個");
    return branches;
}
} // namespace

std::vector<EdgeProperties> parseVentilationBranches(const json& config, std::ostream& logs, long timestep,
                                             const input_series::SeriesTable& series) {
    return parseBranches(config, logs, timestep, series, BranchKind::Ventilation);
}

std::vector<EdgeProperties> parseThermalBranches(const json& config, std::ostream& logs, long timestep,
                                             const input_series::SeriesTable& series) {
    return parseBranches(config, logs, timestep, series, BranchKind::Thermal);
}
