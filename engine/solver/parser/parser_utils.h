#pragma once

#include <set>
#include <string>
#include <string_view>
#include <vector>
#include <stdexcept>
#include <utility>
#include <nlohmann/json.hpp>

#include "parser/input_series.h"

namespace parser_utils {

    // 与えられたインデックスの要素を返す。範囲外なら末尾、空ならフォールバック
    template <typename Series, typename T>
    inline T valueOrLast(const Series& vec, size_t idx, T fallback) {
        if (!vec.empty()) {
            if (idx < vec.size()) return vec[idx];
            return vec.back();
        }
        return fallback;
    }

    // ログ冗長度を設定から読み取る（なければ既定値 1）
    inline int readVerbosity(const nlohmann::json& config) {
        try {
            if (config.contains("simulation") &&
                config["simulation"].contains("log") &&
                config["simulation"]["log"].contains("verbosity")) {
                return config["simulation"]["log"]["verbosity"].get<int>();
            }
        } catch (...) {}
        return 1;
    }

    // 真偽値を "true"/"false" に変換
    inline std::string boolToString(bool v) {
        return v ? "true" : "false";
    }

    // -----------------------------------------------------------------
    // JSON フィールド検証/取得（重複排除用）
    // - required: 無ければ例外
    // - optional: あれば型チェック
    // 例外メッセージは「{prefix}.{key} ...」形式に統一する
    // -----------------------------------------------------------------

    inline std::string makePath(const std::string& prefix, std::string_view key) {
        if (prefix.empty()) return std::string(key);
        return prefix + "." + std::string(key);
    }

    inline void registerKey(std::set<std::string>& seen, const std::string& key,
                            const std::string& where, const char* kind) {
        if (key.empty()) throw std::runtime_error(where + ".key is required");
        if (!seen.insert(key).second)
            throw std::runtime_error(where + ": 重複する" + kind + "名が検出されました: \"" + key + "\"");
    }

    inline void requireString(const nlohmann::json& obj, std::string_view key, const std::string& prefix) {
        const std::string path = makePath(prefix, key);
        if (!obj.contains(std::string(key))) {
            throw std::runtime_error(path + " is required");
        }
        if (!obj[std::string(key)].is_string()) {
            throw std::runtime_error(path + " must be string");
        }
    }

    inline void checkStringIfPresent(const nlohmann::json& obj, std::string_view key, const std::string& prefix) {
        const std::string k(key);
        if (!obj.contains(k)) return;
        const std::string path = makePath(prefix, key);
        if (!obj[k].is_string()) {
            throw std::runtime_error(path + " must be string");
        }
    }

    inline void checkNumberIfPresent(const nlohmann::json& obj, std::string_view key, const std::string& prefix) {
        const std::string k(key);
        if (!obj.contains(k)) return;
        const std::string path = makePath(prefix, key);
        if (!obj[k].is_number()) {
            throw std::runtime_error(path + " must be number");
        }
    }

    inline void checkBooleanIfPresent(const nlohmann::json& obj, std::string_view key, const std::string& prefix) {
        const std::string k(key);
        if (!obj.contains(k)) return;
        const std::string path = makePath(prefix, key);
        if (!obj[k].is_boolean()) {
            throw std::runtime_error(path + " must be boolean");
        }
    }

    inline std::string getStringIfPresent(const nlohmann::json& obj,
                                          std::string_view key,
                                          const std::string& prefix,
                                          const std::string& fallback = {}) {
        checkStringIfPresent(obj, key, prefix);
        const std::string k(key);
        if (!obj.contains(k)) return fallback;
        return obj[k].get<std::string>();
    }

    inline double getNumberIfPresent(const nlohmann::json& obj,
                                     std::string_view key,
                                     const std::string& prefix,
                                     double fallback) {
        checkNumberIfPresent(obj, key, prefix);
        const std::string k(key);
        if (!obj.contains(k)) return fallback;
        return obj[k].get<double>();
    }

    inline bool getBooleanIfPresent(const nlohmann::json& obj,
                                    std::string_view key,
                                    const std::string& prefix,
                                    bool fallback) {
        checkBooleanIfPresent(obj, key, prefix);
        const std::string k(key);
        if (!obj.contains(k)) return fallback;
        return obj[k].get<bool>();
    }

    // 数値または配列を読み、timestep の値を返す。配列は storage に入れる。
    // {"$series": k} は series の配列を共有する。
    inline double readScalarOrSeries(const nlohmann::json& value,
                                     TimeSeries& storage,
                                     size_t timestep,
                                     double fallback,
                                     const std::string& fieldPath,
                                     const input_series::SeriesTable& series) {
        if (const TimeSeries* shared = series.find(value)) {
            storage = *shared;
            return valueOrLast(storage, timestep, fallback);
        }
        if (value.is_array()) {
            std::vector<double> values;
            values.reserve(value.size());
            for (const auto& element : value) {
                if (!element.is_number()) throw std::runtime_error(fieldPath + " must be array<number>");
                values.push_back(element.get<double>());
            }
            storage = std::move(values);
            return valueOrLast(storage, timestep, fallback);
        }
        if (!value.is_number()) throw std::runtime_error(fieldPath + " must be number or array<number>");
        return value.get<double>();
    }

} // namespace parser_utils


