#pragma once

#include <vector>

#include "types/common_types.h"

// 1タイムステップ分の結果を格納する構造体
struct TimestepResult {
    // 圧力関連（pressureCalcがtrueの場合のみ有効）
    // 出力はバイナリ(float32)前提のため、出力用配列は float を内部表現として保持する
    std::vector<float> pressure; // ノード圧力（キー順は VentilationNetwork が提供）
    std::vector<float> flowRate; // 個別ブランチの風量データ（キー順は VentilationNetwork が提供）
    // 移流の質量流量 [kg/s]。ventilation_balance="mass" のときだけ。キー順は flowRate と同一
    std::vector<float> massFlowRate;
    FlowBalanceMap flowBalanceMap;

    // 温度関連（temperatureCalcがtrueの場合のみ有効）
    // temperature は 3 系列に分けて出力する
    std::vector<float> temperature;         // main: normal + aircon + unknown
    std::vector<float> temperatureCapacity; // capacity
    std::vector<float> temperatureLayer;    // layer
    // 湿度（絶対湿度 x）: calc_flag.x が true の場合に有効
    // 出力キー順は ThermalNetwork が提供（schema.humidity_x）
    std::vector<float> humidityX;
    // 湿気移動量（kg/s, 水分基準）: キー順は VentilationNetwork.flow_rate と同一
    std::vector<float> humidityFlux;
    // 濃度（c）: calc_flag.c が true の場合に有効
    // 出力キー順は ThermalNetwork が提供（schema.concentration_c）
    std::vector<float> concentrationC;
    // 汚染物質移動量（濃度×流量, count/s 相当）: キー順は VentilationNetwork.flow_rate と同一
    std::vector<float> concentrationFlux;
    // heat_rate はカテゴリ別に出力する
    std::vector<float> heatRateAdvection;
    std::vector<float> heatRateHeatGeneration;
    std::vector<float> heatRateSolarGain;
    std::vector<float> heatRateNocturnalLoss;
    std::vector<float> heatRateConvection;
    std::vector<float> heatRateConduction;
    std::vector<float> heatRateRadiation;
    std::vector<float> heatRateCapacity;
    HeatBalanceMap heatBalanceMap;

    // エアコン関連（temperatureCalcがtrueの場合のみ有効）
    std::vector<float> airconSensibleHeat; // キー順は AirconController が提供
    std::vector<float> airconLatentHeat;   // キー順は AirconController が提供
    std::vector<float> airconReheat;   // キー順は AirconController が提供
    std::vector<float> airconRoomRH;   // キー順は AirconController が提供
    std::vector<float> airconHumidityUnmet;   // キー順は AirconController が提供
    std::vector<float> airconOperatingMode;   // キー順は AirconController が提供
    std::vector<float> airconTemperatureUnmet;   // キー順は AirconController が提供
    std::vector<float> airconPower;        // キー順は AirconController が提供
    std::vector<float> airconCOP;          // キー順は AirconController が提供

    // 熱交換換気の回収熱量 [W]（キー順は hrv::orderedKeys）
    std::vector<float> hrvSensibleHeat;
    std::vector<float> hrvLatentHeat;

    // その他（将来の拡張用）
    AirconDataMap humidityMap;
    AirconDataMap concentrationMap;

    // 前回の無効系列や途中で失敗した値を残さず、配列の容量は再利用する。
    void clearForReuse() {
        pressure.clear();
        flowRate.clear();
        massFlowRate.clear();
        flowBalanceMap.clear();
        temperature.clear();
        temperatureCapacity.clear();
        temperatureLayer.clear();
        humidityX.clear();
        humidityFlux.clear();
        concentrationC.clear();
        concentrationFlux.clear();
        heatRateAdvection.clear();
        heatRateHeatGeneration.clear();
        heatRateSolarGain.clear();
        heatRateNocturnalLoss.clear();
        heatRateConvection.clear();
        heatRateConduction.clear();
        heatRateRadiation.clear();
        heatRateCapacity.clear();
        heatBalanceMap.clear();
        airconSensibleHeat.clear();
        airconLatentHeat.clear();
        airconReheat.clear();
        airconRoomRH.clear();
        airconHumidityUnmet.clear();
        airconOperatingMode.clear();
        airconTemperatureUnmet.clear();
        airconPower.clear();
        airconCOP.clear();
        hrvSensibleHeat.clear();
        hrvLatentHeat.clear();
        humidityMap.clear();
        concentrationMap.clear();
    }
};

// シミュレーション結果の履歴を格納する構造体
struct SimulationResults {
    std::vector<TimestepResult> timestepHistory;
};


