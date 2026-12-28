#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <type_traits>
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

    template<class T>
    constexpr const char* fieldType() {
        if constexpr (std::is_same_v<T, bool>) return "boolean";
        if constexpr (std::is_same_v<T, std::string>) return "string";
        return "number";
    }

    template<class T>
    bool matchesFieldType(const nlohmann::json& value) {
        if constexpr (std::is_same_v<T, bool>) return value.is_boolean();
        if constexpr (std::is_same_v<T, std::string>) return value.is_string();
        return value.is_number();
    }

    // A missing field may use a default. Explicit null is still a type error.
    template<class T>
    const nlohmann::json* optionalField(const nlohmann::json& obj, std::string_view key,
                                        const std::string& prefix) {
        const auto it = obj.find(std::string(key));
        if (it == obj.end()) return nullptr;
        if (!matchesFieldType<T>(*it))
            throw std::runtime_error(makePath(prefix, key) + " must be " + fieldType<T>());
        return &*it;
    }

    inline std::string requireString(const nlohmann::json& obj, std::string_view key, const std::string& prefix) {
        const auto* value = optionalField<std::string>(obj, key, prefix);
        if (!value) throw std::runtime_error(makePath(prefix, key) + " is required");
        return value->get<std::string>();
    }

    inline std::string getStringIfPresent(const nlohmann::json& obj, std::string_view key,
                                          const std::string& prefix, const std::string& fallback = {}) {
        const auto* value = optionalField<std::string>(obj, key, prefix);
        return value ? value->get<std::string>() : fallback;
    }

    inline double getNumberIfPresent(const nlohmann::json& obj, std::string_view key,
                                     const std::string& prefix, double fallback) {
        const auto* value = optionalField<double>(obj, key, prefix);
        return value ? value->get<double>() : fallback;
    }

    inline bool getBooleanIfPresent(const nlohmann::json& obj, std::string_view key,
                                    const std::string& prefix, bool fallback) {
        const auto* value = optionalField<bool>(obj, key, prefix);
        return value ? value->get<bool>() : fallback;
    }

    inline double getNonnegativeNumberIfPresent(const nlohmann::json& obj, std::string_view key,
                                                const std::string& prefix, double fallback = 0.0) {
        const double value = getNumberIfPresent(obj, key, prefix, fallback);
        if (!(value >= 0.0) || !std::isfinite(value))
            throw std::runtime_error(makePath(prefix, key) + " must be a finite non-negative number");
        return value;
    }

    // Check before narrowing: converting out-of-range JSON numbers to int
    // can wrap or invoke undefined behaviour. Accept only exact integers.
    inline int boundedStepCount(const nlohmann::json& value, int minimum, const std::string& path) {
        if (value.is_number()) {
            const double n = value.get<double>();
            if (n >= minimum && n <= std::numeric_limits<int>::max() && std::floor(n) == n)
                return static_cast<int>(n);
        }
        throw std::runtime_error(path + (minimum == 0 ? " must be a non-negative integer between " : " must be a positive integer between ") +
                                 std::to_string(minimum) + " and " +
                                 std::to_string(std::numeric_limits<int>::max()));
    }

    // Both per-unit overrides and global controls round up to whole steps.
    // Callers validate seconds and supply the original diagnostic prefix.
    inline std::uint32_t durationSteps(double seconds, double dt, const std::string& context) {
        if (seconds == 0.) return 0;
        if (!(dt > 0.))
            throw std::runtime_error(context + " in seconds requires positive simulation.index.timestep");
        const double steps = std::ceil(seconds / dt);
        if (!(steps >= 0.0 && steps <= std::numeric_limits<int>::max()))
            throw std::runtime_error(context + " exceeds representable duration in timesteps");
        return static_cast<std::uint32_t>(steps);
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


