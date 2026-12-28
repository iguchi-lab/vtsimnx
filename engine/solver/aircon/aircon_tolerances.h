#pragma once

// 空調制御の数値許容差。値は既存の直書き 1e-N と同じ。
// 温度 [K] と風量 [m3/s] と湿度 [kg/kg(DA)] を同じ 1e-4 で書かない。

namespace aircon::tol {

constexpr double kSetpointK = 1e-5;          // 実効設定の歩み・要求との一致
constexpr double kTempBandK = 1e-4;          // 室温・コイル・過冷却床の近傍
constexpr double kTempSearchK = 1e-3;        // はさみ打ち幅・コイル下限の検査
constexpr double kCoilHitK = 1e-9;           // コイル床に乗っている判定
constexpr double kHistorySetpointK = 1e-8;   // 吹出湿度割線の設定一致
constexpr double kFloorProbeK = 1.0 + kTempBandK;  // 過冷却の下限を直接試す距離
constexpr double kBracketSpanK = 1e-8;       // 過冷却区間の幅
constexpr double kHumidityDf = 1e-14;        // 割線の残差差
constexpr double kHumidistatX = 1e-8;       // 設定湿度・吹出上下限の判定 [kg/kg(DA)]
constexpr double kSupplyX = 1e-9;            // 吹出湿度の既定許容
constexpr double kDryCoilX = 1e-10;          // 吸込との差がこれ以下なら乾きコイル（除湿 0）
constexpr double kCoilLimitW = 1e-6;         // コイル由来上限が意味を持つ全熱
constexpr double kHeatDenom = 1e-9;          // ρcpV の床（W/K）
constexpr double kHasFlowM3s = 1e-8;         // 探索が風量ありとみなす
constexpr double kHistoryFlowM3s = 1e-7;     // 割線の風量一致

} // namespace aircon::tol
