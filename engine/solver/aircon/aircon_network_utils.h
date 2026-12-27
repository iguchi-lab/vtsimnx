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

// Resolve direction before summing parallel streams. Fan output uses
// actual m3/s. Equipment duty uses the equivalent dry-air volume m_dot/rho0.
struct ProcessFlow {
    double volume = 0.;
    double equivalent = 0.;

    void addInlet(double towardCoil, double densityRatio) {
        if (towardCoil > 0.) {
            volume += towardCoil;
            equivalent += towardCoil * densityRatio;
        }
    }
};

ProcessFlow processFlow(const ThermalNetwork& thermal, const std::string& inlet,
                        const std::string& coil, const FlowRateMap* fallback = nullptr);

// Directed pair sums are only sufficient when individual branches are unavailable.
double getAirconProcessFlowRate(const FlowRateMap& flowRates,
                                const std::string& inNode,
                                const std::string& airconNode);

// 有効な吸込枝の流量加重平均。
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
