#pragma once

#include <cstddef>
#include <filesystem>
#include <nlohmann/json.hpp>

// 入力時系列の float64 バイナリ（Issue #203）。
// 形式: docs/records/solver_input_binary_series_2026-12-14.md
namespace input_series {

inline constexpr const char* kKey = "input_series";
inline constexpr const char* kFormat = "vtsimnx.input_series";
inline constexpr int kVersion = 1;
inline constexpr const char* kPlaceholder = "$series";
inline constexpr const char* kFileSuffix = ".series.f64.bin";

struct LoadStats {
    bool present = false;
    std::size_t arrays = 0;
    std::size_t values = 0;
    std::size_t replaced = 0;
};

// `input_series` が指す系列ファイルを読み、nodes / ventilation_branches /
// thermal_branches の {"$series": k} を数値配列に置き換える。
// 系列ファイルは入力 JSON と同じディレクトリに置く（既定名 `<stem>.series.f64.bin`）。
// `input_series` が無い入力は変更しない。不正な形式は std::runtime_error。
LoadStats resolve(nlohmann::json& config, const std::filesystem::path& inputJsonPath);

// 出力 JSON に添える要約（`input_series` が無ければ null）。
nlohmann::json summary(const nlohmann::json& config);

} // namespace input_series
