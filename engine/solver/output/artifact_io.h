#pragma once

#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

// =============================================================================
// ArtifactIO - 出力（schema.json + float32バイナリ）関連の共通処理
// =============================================================================

namespace ArtifactIO {

// 出力スキーマ（キー配列）: 計算結果は配列で圧縮して出す
struct OutputSchema {
    std::vector<std::string> pressureKeys;
    std::vector<std::string> flowRateKeys;
    // ventilation_balance="mass" のときだけ（空なら series に出さない）
    std::vector<std::string> massFlowRateKeys;
    // 温度は 3 系列に分けて出力する
    std::vector<std::string> temperatureKeys;         // main: normal + aircon + unknown
    std::vector<std::string> temperatureKeysCapacity; // capacity
    std::vector<std::string> temperatureKeysLayer;    // layer
    // 湿度（絶対湿度 x）
    std::vector<std::string> humidityKeys;
    // 湿気移動量（kg/s, 水分基準）
    std::vector<std::string> humidityFluxKeys;
    // 濃度（c）
    std::vector<std::string> concentrationKeys;
    // 汚染物質移動量（濃度×流量, count/s 相当）
    std::vector<std::string> concentrationFluxKeys;
    // heat_rate はカテゴリ別に出力する
    std::vector<std::string> heatRateKeysAdvection;
    std::vector<std::string> heatRateKeysHeatGeneration;
    std::vector<std::string> heatRateKeysSolarGain;
    std::vector<std::string> heatRateKeysNocturnalLoss;
    std::vector<std::string> heatRateKeysConvection;
    std::vector<std::string> heatRateKeysConduction;
    std::vector<std::string> heatRateKeysRadiation;
    std::vector<std::string> heatRateKeysCapacity;

    std::vector<std::string> airconSensibleHeatKeys;
    std::vector<std::string> airconLatentHeatKeys;
    std::vector<std::string> airconReheatKeys;
    std::vector<std::string> airconRoomRHKeys;
    std::vector<std::string> airconHumidityUnmetKeys;
    std::vector<std::string> airconOperatingModeKeys;
    std::vector<std::string> airconTemperatureUnmetKeys;
    std::vector<std::string> airconPowerKeys;
    std::vector<std::string> airconCOPKeys;
    std::vector<std::string> hrvSensibleHeatKeys;
    std::vector<std::string> hrvLatentHeatKeys;

    bool initialized = false;
};

// 現在時刻（epoch ms）
long long epochMillis();

// JSON をファイルに書き出す（失敗時は false, err に理由）
bool writeJsonToFile(const char* path, const nlohmann::json& j, std::string& err);

// schema.json（バイナリ出力のメタ情報）
nlohmann::json schemaToJson(long length, long timestepSec, const OutputSchema& s);

// float32 little-endian の配列をバイナリで書き出す。
// v.size() は expectedSize と一致必須（不一致・書き込み失敗は false）。
bool writeFloat32ArrayBinary(std::ofstream& ofs,
                             const std::vector<float>& v,
                             size_t expectedSize,
                             std::string& err);

} // namespace ArtifactIO
