#pragma once

#include "network/thermal_network.h"
#include "vtsim_solver.h"
#include "aircon/aircon_operation_mode.h"

#include <string>
#include <vector>

namespace aircon::network_utils {

OperationMode fanMode(const VertexProperties& node);

struct PassiveSupplyOutletConstraint {
    std::string outletKey;
    double supplyXUpperBound;
    double outletXUpperBound;
};

// Zero-storage discharge nodes reached by actual AC outflow, including nodes
// with reverse inflow from rooms. Their mixed state must also be unsaturated.
std::vector<std::string> supplyOutletKeys(
    const ThermalNetwork& thermalNetwork, const VertexProperties& airconNode);

// Only zero-capacity, source-free, purely advective discharge plenums with one
// upstream AC qualify. Occupied rooms and mixing/storage networks remain free.
std::vector<PassiveSupplyOutletConstraint> passiveSupplyOutletConstraints(
    const ThermalNetwork& thermalNetwork, const VertexProperties& airconNode);

double getFlowRate(const FlowRateMap& flowRates,
                   const std::string& source,
                   const std::string& target);

// 空調処理風量: 還気枝 (in→aircon) を優先し、無ければ吹出枝の絶対値。
// 還気+吹出の双方向固定流量を getFlowRate でネットすると 0 になるため分離する。
double getAirconProcessFlowRate(const FlowRateMap& flowRates,
                                const std::string& inNode,
                                const std::string& airconNode);

// 空調処理枝の ṁ/(ρ0·q)。熱回路網の移流枝が運ぶ advection_density_ratio を、
// getAirconProcessFlowRate と同じ向きの枝（還気優先）で流量重み付けして返す。
// 体積収支・指定風量の枝・枝が無いときは 1。
double getAirconProcessMassFlowRatio(const ThermalNetwork& thermalNetwork,
                                     const std::string& inNode,
                                     const std::string& airconNode);

bool tryGetTempFromThermalNetwork(const ThermalNetwork& thermalNetwork,
                                  const std::string& nodeKey,
                                  double& outTemp);

// ON/OFF 判定用の制御室温。set_node があれば必須（欠落は例外）、無ければ aircon ノード、
// それも無ければ aircon.current_t。
double getControlledRoomTemperature(const ThermalNetwork& thermalNetwork,
                                    const VertexProperties& airconNode);

double getAbsoluteHumidityFromNode(const ThermalNetwork& thermalNetwork,
                                   const std::string& nodeKey);

} // namespace aircon::network_utils
