#include "parser/input_series.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using nlohmann::json;
namespace fs = std::filesystem;

namespace input_series {
namespace {

constexpr const char* kSections[] = {"nodes", "ventilation_branches", "thermal_branches"};

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error(std::string(kKey) + ": " + msg);
}

bool isPlaceholder(const json& v) {
    return v.is_object() && v.size() == 1 && v.contains(kPlaceholder);
}

bool hostIsLittleEndian() {
    const std::uint16_t one = 1;
    unsigned char first = 0;
    std::memcpy(&first, &one, 1);
    return first == 1;
}

std::size_t requireCount(const json& v, const std::string& path) {
    if (!v.is_number_unsigned() && !(v.is_number_integer() && v.get<std::int64_t>() >= 0)) {
        fail(path + " must be a non-negative integer");
    }
    return v.get<std::size_t>();
}

const std::string& requireStringEq(const json& meta, const char* key, const std::string& expected) {
    if (!meta.contains(key) || !meta[key].is_string()) {
        fail(std::string(key) + " is required and must be string");
    }
    const auto& s = meta[key].get_ref<const std::string&>();
    if (s != expected) {
        fail(std::string(key) + " must be \"" + expected + "\" (got \"" + s + "\")");
    }
    return s;
}

fs::path seriesFilePath(const json& meta, const fs::path& inputJsonPath) {
    std::string name;
    if (meta.contains("file")) {
        if (!meta["file"].is_string()) fail("file must be string");
        name = meta["file"].get<std::string>();
        // 入力 JSON と同じディレクトリのファイルだけを許す
        if (name.empty() || name == "." || name == ".." ||
            name.find('/') != std::string::npos || name.find('\\') != std::string::npos) {
            fail("file must be a plain file name next to the input JSON: \"" + name + "\"");
        }
    } else {
        name = inputJsonPath.stem().string() + kFileSuffix;
    }
    return inputJsonPath.parent_path() / name;
}

// 配列ごとに読む。ファイル全体の写しは作らない。
std::vector<TimeSeries> readFloat64Arrays(const fs::path& path, std::size_t expectedValues,
                                          const std::vector<std::pair<std::size_t, std::size_t>>& arrays) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs) fail("cannot open series file: " + path.string());
    ifs.seekg(0, std::ios::end);
    const std::streamoff size = ifs.tellg();
    if (expectedValues > static_cast<std::size_t>(std::numeric_limits<std::streamoff>::max() / 8) ||
        size != static_cast<std::streamoff>(expectedValues * 8)) {
        fail("series file size mismatch: " + path.string() + " has " + std::to_string(size) +
             " bytes, expected " + std::to_string(expectedValues) + " float64 values");
    }
    const bool swapBytes = !hostIsLittleEndian();
    std::vector<TimeSeries> out;
    out.reserve(arrays.size());
    for (const auto& [offset, length] : arrays) {
        std::vector<double> data(length);
        if (length > 0) {
            const auto bytes = static_cast<std::streamsize>(length * 8);
            ifs.seekg(static_cast<std::streamoff>(offset * 8), std::ios::beg);
            ifs.read(reinterpret_cast<char*>(data.data()), bytes);
            if (ifs.gcount() != bytes) fail("failed to read series file: " + path.string());
        }
        if (swapBytes) {
            for (double& v : data) {
                unsigned char b[sizeof(double)];
                std::memcpy(b, &v, sizeof(double));
                std::reverse(b, b + sizeof(double));
                std::memcpy(&v, b, sizeof(double));
            }
        }
        out.emplace_back(std::move(data));
    }
    return out;
}

std::vector<std::pair<std::size_t, std::size_t>> parseArrays(const json& meta, std::size_t values) {
    if (!meta.contains("arrays") || !meta["arrays"].is_array()) {
        fail("arrays is required and must be array of [offset, length]");
    }
    const auto& arrays = meta["arrays"];
    std::vector<std::pair<std::size_t, std::size_t>> out;
    out.reserve(arrays.size());
    for (std::size_t i = 0; i < arrays.size(); ++i) {
        const std::string path = "arrays[" + std::to_string(i) + "]";
        const auto& a = arrays[i];
        if (!a.is_array() || a.size() != 2) fail(path + " must be [offset, length]");
        const std::size_t offset = requireCount(a[0], path + "[0]");
        const std::size_t length = requireCount(a[1], path + "[1]");
        if (offset > values || length > values - offset) {
            fail(path + " is out of range (values=" + std::to_string(values) + ")");
        }
        out.emplace_back(offset, length);
    }
    return out;
}

void rejectUnresolvedPlaceholders(const json& config) {
    for (const char* section : kSections) {
        if (!config.contains(section) || !config[section].is_array()) continue;
        const auto& items = config[section];
        for (std::size_t i = 0; i < items.size(); ++i) {
            if (!items[i].is_object()) continue;
            for (auto it = items[i].begin(); it != items[i].end(); ++it) {
                if (isPlaceholder(it.value())) {
                    fail(std::string(section) + "[" + std::to_string(i) + "]." + it.key() +
                         " uses {\"$series\"} but the input has no input_series");
                }
            }
        }
    }
}

} // namespace

const TimeSeries* SeriesTable::find(const json& value) const {
    return isPlaceholder(value) ? &arrays_.at(value[kPlaceholder].get<std::size_t>()) : nullptr;
}

SeriesTable load(const json& config, const fs::path& inputJsonPath) {
    if (!config.is_object() || !config.contains(kKey)) {
        rejectUnresolvedPlaceholders(config);
        return {};
    }
    const auto& meta = config[kKey];
    if (!meta.is_object()) fail("must be object");
    requireStringEq(meta, "format", kFormat);
    if (!meta.contains("version") || !meta["version"].is_number_integer()) {
        fail("version is required and must be integer");
    }
    const auto version = meta["version"].get<std::int64_t>();
    if (version != kVersion) {
        fail("unsupported version " + std::to_string(version) + " (this solver reads version " +
             std::to_string(kVersion) + ")");
    }
    requireStringEq(meta, "dtype", "float64");
    requireStringEq(meta, "byte_order", "little");
    if (!meta.contains("values")) fail("values is required");
    const std::size_t values = requireCount(meta["values"], "values");
    const auto ranges = parseArrays(meta, values);
    auto arrays = readFloat64Arrays(seriesFilePath(meta, inputJsonPath), values, ranges);

    std::size_t references = 0;
    for (const char* section : kSections) {
        if (!config.contains(section) || !config[section].is_array()) continue;
        const auto& items = config[section];
        for (std::size_t i = 0; i < items.size(); ++i) {
            if (!items[i].is_object()) continue;
            for (auto it = items[i].begin(); it != items[i].end(); ++it) {
                if (!isPlaceholder(it.value())) continue;
                const auto& ref = it.value()[kPlaceholder];
                if (!ref.is_number_integer() || ref.get<std::int64_t>() < 0 ||
                    ref.get<std::size_t>() >= arrays.size()) {
                    fail(std::string(section) + "[" + std::to_string(i) + "]." + it.key() +
                         ": $series must be an index into arrays (size " + std::to_string(arrays.size()) + ")");
                }
                ++references;
            }
        }
    }
    return {std::move(arrays), references};
}

json summary(const json& config) {
    if (!config.is_object() || !config.contains(kKey) || !config[kKey].is_object()) return nullptr;
    const auto& meta = config[kKey];
    json out = json::object();
    for (const char* key : {"format", "version", "values", "sha256"}) {
        if (meta.contains(key)) out[key] = meta[key];
    }
    if (meta.contains("arrays") && meta["arrays"].is_array()) out["arrays"] = meta["arrays"].size();
    return out;
}

} // namespace input_series
