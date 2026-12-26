#pragma once

#include <cstddef>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <utility>
#include <vector>

#include "types/time_series.h"

// 入力時系列の float64 バイナリ（Issue #203）。
// 形式: docs/records/solver_input_binary_series_2026-12-14.md
namespace input_series {

inline constexpr const char* kKey = "input_series";
inline constexpr const char* kFormat = "vtsimnx.input_series";
inline constexpr int kVersion = 1;
inline constexpr const char* kPlaceholder = "$series";
inline constexpr const char* kFileSuffix = ".series.f64.bin";

// 系列ファイルの内容。JSON の {"$series": k} は配列へ戻さず、この表の k 番目を共有する。
class SeriesTable {
public:
    SeriesTable() = default;
    SeriesTable(std::vector<TimeSeries> arrays, std::size_t references)
        : arrays_(std::move(arrays)), references_(references), present_(true) {}

    bool present() const { return present_; }
    std::size_t arrays() const { return arrays_.size(); }
    std::size_t references() const { return references_; }
    // value が {"$series": k} なら該当する系列、それ以外は nullptr。
    const TimeSeries* find(const nlohmann::json& value) const;

private:
    std::vector<TimeSeries> arrays_;
    std::size_t references_ = 0;
    bool present_ = false;
};

// `input_series` が指す系列ファイルを読み、nodes / ventilation_branches /
// thermal_branches の {"$series": k} の番号を検査する。config は変更しない。
// 系列ファイルは入力 JSON と同じディレクトリに置く（既定名 `<stem>.series.f64.bin`）。
// `input_series` が無い入力では present() が false の表を返す。不正な形式は std::runtime_error。
SeriesTable load(const nlohmann::json& config, const std::filesystem::path& inputJsonPath);

// 出力 JSON に添える要約（`input_series` が無ければ null）。
nlohmann::json summary(const nlohmann::json& config);

} // namespace input_series
