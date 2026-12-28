#include "nodes_parser.h"
#include "parser_utils.h"
#include "utils/utils.h"
#include "aircon/aircon_spec_validation.h"
#include <cmath>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

using nlohmann::json;

namespace {

static inline void requireNonNegativeSeriesOrScalar(const json& nodeJson,
                                                    const char* field,
                                                    const std::string& nodePrefix,
                                                    const input_series::SeriesTable& series) {
    if (!nodeJson.contains(field)) return;
    const auto& v = nodeJson[field];
    auto checkOne = [&](double x) {
        if (!std::isfinite(x) || x < 0.0) {
            throw std::runtime_error(nodePrefix + "." + field +
                                     " must be finite and >= 0");
        }
    };
    if (const TimeSeries* shared = series.find(v)) {
        for (double value : *shared) checkOne(value);
    } else if (v.is_array()) {
        for (const auto& e : v) {
            if (!e.is_number()) {
                throw std::runtime_error(nodePrefix + "." + field + " must be number or array<number>");
            }
            checkOne(e.get<double>());
        }
    } else if (v.is_number()) {
        checkOne(v.get<double>());
    }
}

static inline void validateNodeReferences(const std::vector<VertexProperties>& nodes,
                                          const std::set<std::string>& keys) {

    auto requireExists = [&](const std::string& ownerKey,
                             const char* field,
                             const std::string& ref) {
        if (ref.empty()) return;
        if (keys.find(ref) == keys.end()) {
            throw std::runtime_error(
                std::string("nodes key=\"") + ownerKey + "\"." + field +
                " references missing node \"" + ref + "\"");
        }
    };

    for (const auto& n : nodes) {
        requireExists(n.key, "ref_node", n.ref_node);
        requireExists(n.key, "set_node", n.set_node);
        requireExists(n.key, "in_node", n.in_node);
        requireExists(n.key, "outside_node", n.outside_node);
    }
}

void readNodeIdentityAndFlags(const json& nodeJson,
                              const std::string& nodePrefix,
                              VertexProperties& node,
                              std::set<std::string>& seenKeys,
                              const input_series::SeriesTable& series) {
    // 必須/基本フィールド
    parser_utils::requireString(nodeJson, "key", nodePrefix);
    const auto text = [&](const char* key) { return parser_utils::getStringIfPresent(nodeJson, key, nodePrefix); };
    node.name = text("name");
    parser_utils::requireString(nodeJson, "type", nodePrefix);
    node.subtype = text("subtype");
    node.comment = text("comment");
    node.ref_node = text("ref_node");
    node.in_node = text("in_node");
    node.set_node = text("set_node");
    node.outside_node = text("outside_node");
    node.model = text("model");
    parser_utils::checkNumberIfPresent(nodeJson, "moisture_capacity", nodePrefix);
    node.key = nodeJson["key"].get<std::string>();
    parser_utils::registerKey(seenKeys, node.key, nodePrefix, "ノード");
    node.type = nodeJson["type"].get<std::string>();

    // 計算フラグ
    node.calc_p = parser_utils::getBooleanIfPresent(nodeJson, "calc_p", nodePrefix, node.calc_p);
    node.calc_t = parser_utils::getBooleanIfPresent(nodeJson, "calc_t", nodePrefix, node.calc_t);
    node.calc_x = parser_utils::getBooleanIfPresent(nodeJson, "calc_x", nodePrefix, node.calc_x);
    node.calc_c = parser_utils::getBooleanIfPresent(nodeJson, "calc_c", nodePrefix, node.calc_c);

    // 濃度関連: c>=0, beta>=0
    requireNonNegativeSeriesOrScalar(nodeJson, "c", nodePrefix, series);
    requireNonNegativeSeriesOrScalar(nodeJson, "beta", nodePrefix, series);
}

void readNodeSeries(const json& nodeJson,
                    const std::string& nodePrefix,
                    VertexProperties& node,
                    long timestep,
                    const input_series::SeriesTable& series) {
    // 時系列ベクトル（配列/単一値の両対応）
    auto readSeries = [&](const char* field, TimeSeries& storage, double fallback) -> double {
        return parser_utils::readScalarOrSeries(
            nodeJson[field],
            storage,
            static_cast<size_t>(timestep),
            fallback,
            nodePrefix + "." + field,
            series);
    };
    auto readIfPresent = [&](const char* key, TimeSeries& storage, double& current) {
        if (nodeJson.contains(key)) current = readSeries(key, storage, 0.0);
    };
    readIfPresent("p", node.p, node.current_p);
    readIfPresent("t", node.t, node.current_t);
    readIfPresent("x", node.x, node.current_x);
    readIfPresent("c", node.c, node.current_c);
    readIfPresent("beta", node.beta, node.current_beta);
    readIfPresent("w", node.w, node.current_w);
    // 未知数の状態量は初期値だけを使う。配列を残すと updateForTimestep が各時刻に
    // 前の解を上書きするので、一定の配列は初期値として畳み、変化する配列は拒否する。
    auto keepStateAsInitialValue = [&](bool unknown, const char* field, const char* flag,
                                       TimeSeries& storage) {
        if (!unknown || storage.empty()) return;
        const double first = storage.front();
        for (double v : storage) {
            if (v != first) {
                throw std::runtime_error(nodePrefix + "." + field + " must be a scalar initial value when " +
                                         flag + "=true (a time-varying series would overwrite the solved state)");
            }
        }
        storage.clear();
    };
    keepStateAsInitialValue(node.calc_x, "x", "calc_x", node.x);
    keepStateAsInitialValue(node.calc_x, "w", "calc_x", node.w);
    keepStateAsInitialValue(node.calc_c, "c", "calc_c", node.c);
    if (nodeJson.contains("pre_temp")) {
        node.current_requested_pre_temp =
            readSeries("pre_temp", node.pre_temp, node.current_requested_pre_temp);
        node.current_pre_temp = node.current_requested_pre_temp;
    }
    if (nodeJson.contains("pre_rh")) {
        node.current_pre_rh = readSeries("pre_rh", node.pre_rh, node.current_pre_rh);
    }
}

void readNodeModes(const json& nodeJson,
                   const std::string& nodePrefix,
                   VertexProperties& node,
                   long timestep,
                   const json& config) {
    // モード（配列/単一値の両対応）
    if (nodeJson.contains("mode")) {
        const auto& mj = nodeJson["mode"];
        if (mj.is_array()) {
            node.mode.clear();
            node.mode.reserve(mj.size());
            for (const auto& v : mj) {
                node.mode.push_back(parseAirconRequestedModeJson(v, nodePrefix + ".mode"));
            }
            const size_t ts = timestep < 0 ? 0u : static_cast<size_t>(timestep);
            node.current_mode = parser_utils::valueOrLast(node.mode, ts, node.current_mode);
        } else {
            node.current_mode = parseAirconRequestedModeJson(mj, nodePrefix + ".mode");
        }
    }

    if (nodeJson.contains("control_mode")) {
        node.control_mode =
            parseAirconControlMode(nodeJson.at("control_mode").get<std::string>(),
                                   nodePrefix + ".control_mode");
    }
    node.max_overcooling = parser_utils::getNumberIfPresent(nodeJson, "max_overcooling", nodePrefix, 2.0);
    node.min_coil_temperature = parser_utils::getNumberIfPresent(nodeJson, "min_coil_temperature", nodePrefix, 5.0);
    node.reheat_cop = parser_utils::getNumberIfPresent(nodeJson, "reheat_cop", nodePrefix, 1.0);
    if (!(node.max_overcooling >= 0.0 && std::isfinite(node.max_overcooling)) ||
        !(node.min_coil_temperature >= 0.0 && node.min_coil_temperature <= 20.0) ||
        !(node.reheat_cop > 0.0) || !std::isfinite(node.reheat_cop))
        throw std::runtime_error(nodePrefix + ": invalid humidity control limits");
    const bool ideal = idealRoomLoadControlMode(node.control_mode);
    if (!humidityControlMode(node.control_mode) && !ideal) return;

    const std::string label = ideal ? "ideal_room_load" : "humidistat";
    if (node.current_mode == AirconRequestedMode::Auto)
        throw std::runtime_error(nodePrefix + ": " + label + " requires explicit COOLING/HEATING/OFF");
    if (!config.at("simulation").at("calc_flag").value("x", false))
        throw std::runtime_error(nodePrefix + ": humidity setpoint modes require calc_flag.x=true");

    // Check scalar and scheduled commands without copying an annual series.
    const auto count = node.mode.empty() ? 1u : node.mode.size();
    for (size_t i = 0; i < count; ++i) {
        const auto mode = parser_utils::valueOrLast(node.mode, i, node.current_mode);
        if (mode == AirconRequestedMode::Auto)
            throw std::runtime_error(nodePrefix + ": " + label + " does not support AUTO");
        const double rh = parser_utils::valueOrLast(node.pre_rh, i, node.current_pre_rh);
        if (mode == AirconRequestedMode::Cooling && !(rh > 0.0 && rh <= 100.0))
            throw std::runtime_error(nodePrefix + ": cooling with humidity setpoint requires valid pre_rh");
    }
}

void readNodeEquipment(const json& nodeJson,
                       const std::string& nodePrefix,
                       VertexProperties& node,
                       const json& config) {
    // 容積
    if (nodeJson.contains("v")) {
        node.v = parser_utils::getNumberIfPresent(nodeJson, "v", nodePrefix, 0.0);
    }
    if (nodeJson.contains("moisture_capacity")) {
        node.moisture_capacity =
            parser_utils::getNumberIfPresent(nodeJson, "moisture_capacity", nodePrefix, 0.0);
    }

    // エアコン仕様原本
    if (nodeJson.contains("ac_spec")) node.ac_spec = nodeJson["ac_spec"];
    if (nodeJson.contains("vol_zero")) {
        node.vol_zero =
            parser_utils::getNumberIfPresent(nodeJson, "vol_zero", nodePrefix, 0.0);
        if (!(node.vol_zero >= 0.0) || !std::isfinite(node.vol_zero)) {
            throw std::runtime_error(nodePrefix + ".vol_zero must be a finite non-negative number");
        }
    }

    if (node.type == "aircon") {
        const bool needsTimestep =
            nodeJson.contains("min_on_seconds") || nodeJson.contains("min_off_seconds");
        double dtSeconds = 0.0;
        if (needsTimestep) {
            if (!config.contains("simulation") || !config["simulation"].is_object() ||
                !config["simulation"].contains("index") || !config["simulation"]["index"].is_object() ||
                !config["simulation"]["index"].contains("timestep")) {
                throw std::runtime_error(nodePrefix +
                                         ": duration in seconds requires simulation.index.timestep");
            }
            dtSeconds = config["simulation"]["index"].at("timestep").get<double>();
        }
        auto readDurationOverride = [&](const char* stepsKey,
                                        const char* secondsKey,
                                        std::optional<std::uint32_t>& out) {
            if (nodeJson.contains(stepsKey) && nodeJson.contains(secondsKey)) {
                throw std::runtime_error(nodePrefix + ": specify only one of " + std::string(stepsKey) +
                                         " and " + secondsKey);
            }
            if (nodeJson.contains(stepsKey)) {
                const auto& value = nodeJson[stepsKey];
                if (!value.is_number_integer() || value.get<int>() < 0) {
                    throw std::runtime_error(nodePrefix + "." + stepsKey +
                                             " must be a non-negative integer");
                }
                out = static_cast<std::uint32_t>(value.get<int>());
                return;
            }
            if (nodeJson.contains(secondsKey)) {
                const double seconds = parser_utils::getNumberIfPresent(nodeJson, secondsKey, nodePrefix, 0.0);
                if (!(seconds >= 0.0) || !std::isfinite(seconds)) {
                    throw std::runtime_error(nodePrefix + "." + secondsKey +
                                             " must be a finite non-negative number");
                }
                if (seconds == 0.0) {
                    out = 0;
                } else {
                    if (!(dtSeconds > 0.0)) {
                        throw std::runtime_error(nodePrefix + ": duration in seconds requires positive "
                                                               "simulation.index.timestep");
                    }
                    out = static_cast<std::uint32_t>(std::ceil(seconds / dtSeconds));
                }
            }
        };
        readDurationOverride("min_on_timesteps", "min_on_seconds", node.min_on_timesteps);
        readDurationOverride("min_off_timesteps", "min_off_seconds", node.min_off_timesteps);
    }
}

void readNodeBoundaries(const json& nodeJson,
                        const std::string& nodePrefix,
                        VertexProperties& node,
                        int verbosity,
                        std::ostream& logs) {
    // 型が aircon の場合、モデル未指定時は RAC をデフォルトにし、仕様を初期化
    if (node.type == "aircon") {
        if (nodeJson.contains("heating_setpoint") || nodeJson.contains("cooling_setpoint")) {
            if (nodeJson.contains("pre_temp"))
                throw std::runtime_error(nodePrefix + ": pre_temp cannot be combined with dual setpoints");
            using Mode = AirconRequestedMode;
            const double heat = parser_utils::getNumberIfPresent(nodeJson, "heating_setpoint", nodePrefix, NAN);
            const double cool = parser_utils::getNumberIfPresent(nodeJson, "cooling_setpoint", nodePrefix, NAN);
            if (!std::isfinite(heat) || !std::isfinite(cool) || !(heat < cool))
                throw std::runtime_error(nodePrefix + ": require finite heating_setpoint < cooling_setpoint");
            const auto valid = [](Mode m) { return m == Mode::Auto || m == Mode::Off; };
            if (node.control_mode != AirconControlMode::TemperaturePriority ||
                (node.mode.empty() ? node.current_mode != Mode::Auto
                                   : !std::all_of(node.mode.begin(), node.mode.end(), valid)))
                throw std::runtime_error(nodePrefix + ": dual setpoints require temperature_priority and AUTO/OFF");
            node.auto_setpoints.emplace(heat, cool);
        } else if (!nodeJson.contains("pre_temp")) {
            throw std::runtime_error(
                nodePrefix + ".pre_temp is required for aircon nodes "
                "(omitting it would silently use 20 C)");
        }
        if (node.model.empty()) {
            node.model = "RAC";
            if (verbosity >= 1) {
                writeLog(logs, "  [INFO] aircon node: model が未指定のため RAC をデフォルト適用しました: key=" + node.key);
            }
        }
        if (node.ac_spec.is_null()) node.ac_spec = nlohmann::json::object();
        node.initializeAirconSpec();
        if (node.mode.empty())
            aircon::validateSpec(node.ac_spec, node.model, node.control_mode, {node.current_mode}, node.vol_zero);
        else
            aircon::validateSpec(node.ac_spec, node.model, node.control_mode, node.mode, node.vol_zero);
    }

    // 重要: エアコンノード（吹出側）は A案で「未知温度」として解く必要がある。
    // 入力で calc_t が省略されるケースがあるため、その場合はデフォルトで calc_t=true にする。
    if (node.type == "aircon" && !nodeJson.contains("calc_t")) {
        node.calc_t = true;
        if (verbosity >= 1) {
            writeLog(logs, "  [INFO] aircon node: calc_t が未指定のため true をデフォルト適用しました: key=" + node.key);
        }
    }

    // 吹出絶対湿度 supplyX は固定境界（current_x）。calc_x=true だと湿度ソルバが
    // 上書きし、外側ループが SupplyHumidityChanged で無限再計算する。
    if (node.type == "aircon" && node.calc_x) {
        node.calc_x = false;
        if (verbosity >= 1) {
            writeLog(logs,
                     "  [INFO] aircon node: calc_x=true は吹出湿度境界と衝突するため false に強制しました: key=" +
                         node.key);
        }
    }

    // 熱交換換気の給気ノードは T/x 固定境界（コントローラが毎ステップ更新）
    if (node.type == "hrv") {
        node.calc_t = false;
        node.calc_x = false;
        if (node.model.empty()) node.model = "sensible";
        if (verbosity >= 1) {
            writeLog(logs, "  [INFO] hrv node: calc_t/calc_x を false（給気境界）に設定: key=" + node.key);
        }
    }
}

} // namespace

std::vector<VertexProperties> parseNodes(const json& config, std::ostream& logs, long timestep,
                                             const input_series::SeriesTable& series) {
    std::vector<VertexProperties> nodes;

    if (!config.contains("nodes") || !config["nodes"].is_array()) {
        writeLog(logs, "  [WARN] nodes 配列が見つかりません。");
        return nodes;
    }

    const int verbosity = parser_utils::readVerbosity(config);
    const size_t total = config["nodes"].size();
    nodes.reserve(total);
    size_t index = 0;
    std::set<std::string> seenKeys;
    for (const auto& nodeJson : config["nodes"]) {
        ++index;
        VertexProperties node{};
        const std::string nodePrefix = "nodes[" + std::to_string(index-1) + "]";

        readNodeIdentityAndFlags(nodeJson, nodePrefix, node, seenKeys, series);
        readNodeSeries(nodeJson, nodePrefix, node, timestep, series);
        readNodeModes(nodeJson, nodePrefix, node, timestep, config);
        readNodeEquipment(nodeJson, nodePrefix, node, config);
        readNodeBoundaries(nodeJson, nodePrefix, node, verbosity, logs);

        // timestep に応じた更新ヘルパ（保守目的）
        node.updateForTimestep(timestep);

        nodes.push_back(std::move(node));
        if (verbosity >= 2) {
            std::ostringstream oss;
            oss << "    ノード: "
                << index << "/" << total << ": "
                << nodes.back().key << ", "
                << nodes.back().name << ", "
                << nodes.back().type << ", "
                << nodes.back().subtype;
            writeLog(logs, oss.str());
        }
    }

    validateNodeReferences(nodes, seenKeys);

    {
        std::ostringstream oss;
        oss << "  全てのノードデータを読み込みました: " << nodes.size() << "個";
        writeLog(logs, oss.str());
    }
    return nodes;
}
