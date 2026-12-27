#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/humidity/humidity_solver.h"
#include "core/humidity/humidity_coupling.h"
#include "core/humidity/supersaturation_diagnostics.h"
#include "aircon/aircon_humidity_control.h"
#include "network/humidity_network.h"
#include "network/thermal_network.h"
#include "network/ventilation_network.h"
#include "simulation_coupled_step.h"
#include "simulation_error.h"
#include "simulation_inner_coupling.h"
#include "simulation_runner_helpers.h"
#include "simulation_timestep_state.h"
#include "types/common_types.h"

namespace {

void expectTrue(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error(msg);
}

void expectNear(double actual, double expected, double tol, const std::string& msg) {
    if (!std::isfinite(actual)) throw std::runtime_error(msg + " (actual non-finite)");
    const double diff = std::abs(actual - expected);
    if (diff > tol) {
        std::ostringstream oss;
        oss << msg << " actual=" << actual << " expected=" << expected
            << " diff=" << diff << " tol=" << tol;
        throw std::runtime_error(oss.str());
    }
}

VertexProperties makeNode(const std::string& key, bool calcX, double V, double x0) {
    VertexProperties v{};
    v.key = key;
    v.type = "normal";
    v.calc_x = calcX;
    v.v = V;
    v.current_x = x0;
    v.current_w = x0;
    v.current_t = 20.0;
    return v;
}

EdgeProperties makeVent(const std::string& key,
                        const std::string& s,
                        const std::string& t,
                        double flow_m3s,
                        double gen = 0.0) {
    EdgeProperties e{};
    e.key = key;
    e.unique_id = key;
    e.type = "fixed_flow";
    e.source = s;
    e.target = t;
    e.current_enabled = true;
    e.flow_rate = flow_m3s;
    e.current_vol = flow_m3s;
    e.vol = {flow_m3s};
    e.current_humidity_generation = gen;
    return e;
}

EdgeProperties makeMoistureLink(const std::string& key,
                                const std::string& s,
                                const std::string& t,
                                double k) {
    EdgeProperties e{};
    e.key = key;
    e.unique_id = key;
    e.type = "conductance";
    e.source = s;
    e.target = t;
    e.current_enabled = true;
    e.conductance = 1.0;
    e.moisture_conductance = k;
    return e;
}

SimulationConstants makeConstants() {
    SimulationConstants c{};
    c.logVerbosity = 0;
    c.humidityCalc = true;
    c.pressureCalc = false;
    c.temperatureCalc = false;
    c.timestep = 3600;
    c.humiditySolverTolerance = 1e-10;
    return c;
}


void testHumidityObservationNodes() {
    ThermalNetwork net;
    const auto room = net.addNode(makeNode("room", true, 30., 0.02));
    auto material = makeNode("material", true, 0., 0.2);
    material.type = "layer";
    net.addNode(material);
    auto unit = makeNode("unit1", false, 0., 0.02);
    unit.type = "aircon";
    unit.control_mode = AirconControlMode::IdealRoomLoad;
    unit.current_mode = AirconRequestedMode::Cooling;
    unit.current_pre_rh = 55.;
    unit.set_node = "room";
    unit.on = true;
    unit.aircon_step.required_moisture_kg_s = 0.0003;
    const auto a = net.addNode(unit);
    unit.key = "unit2";
    unit.aircon_step.required_moisture_kg_s = 0.0002;
    const auto b = net.addNode(unit);
    expectTrue(net.humidityObservationNodes().air.size() == 3, "exclude material");
    auto hrv = makeNode("exchanger", false, 0., 0.02);
    hrv.type = "hrv";
    const auto exchanger = net.addNode(hrv);
    const auto& candidates = net.humidityObservationNodes();
    expectTrue(candidates.aircons == std::vector<Vertex>({a,b}), "equipment order after add");
    expectTrue(candidates.recovery == std::vector<Vertex>({exchanger}), "HRV membership after add");
    expectTrue(candidates.air == std::vector<Vertex>({room, a, b, exchanger}), "air order after add");
    expectTrue(candidates.idealUnits == std::vector<Vertex>({a, b}), "ideal unit order");
    auto& graph = net.getGraph();
    nlohmann::json actual, reference;
    for (std::size_t step = 1; step <= 4; ++step) {
        if (step == 2) {
            graph[a].on = false;
            graph[room].current_x = 0.005;
        } else if (step == 3) {
            graph[b].current_mode = AirconRequestedMode::Heating;
            graph[exchanger].current_x = std::numeric_limits<double>::quiet_NaN();
        } else if (step == 4) {
            graph[a].on = true;
            graph[a].aircon_step.required_moisture_kg_s = 0.0006;
            graph[room].current_x = 0.025;
        }
        std::vector<Vertex> air;
        double full = 0.;
        for (auto v : graph.vertices()) {
            const auto& n = graph[v];
            if (n.type == "normal" || n.type == "aircon" || n.type == "hrv") air.push_back(v);
            if (aircon::humidity_control::idealRoomLoadHumidityActive(n) && n.set_node == "room" &&
                std::isfinite(n.aircon_step.required_moisture_kg_s))
                full += std::max(0., n.aircon_step.required_moisture_kg_s);
        }
        core::humidity::recordSupersaturation(reference, graph, step, air);
        core::humidity::recordSupersaturation(actual, graph, step, candidates.air);
        expectTrue(actual == reference, "supersaturation counts, endpoints and maximum match full scan");
        const auto removal = aircon::humidity_control::idealRemovalByRoom(graph, candidates.idealUnits);
        const double selected = removal.empty() ? 0. : removal.at("room");
        expectTrue(selected == full && -full + selected == 0., "ideal sink and moisture residual match");
    }
    expectTrue(actual.size() == 4 && actual.at("room").at("steps") == 2 &&
               actual.at("exchanger").at("steps") == 2, "only current supersaturated air");
    std::ostringstream logs;
    net.buildFromData({}, {}, {}, makeConstants(), logs);
    expectTrue(net.humidityObservationNodes().air.empty() &&
               net.humidityObservationNodes().idealUnits.empty() &&
               net.nodeGroups().aircons.empty() && net.nodeGroups().recovery.empty(), "rebuild clears candidates");
}

} // namespace

int main() {
    try {
        using namespace core::humidity;
        expectTrue(waterRowScale(0.,60.)==1. && waterRowScale(30.,60.)==2., "mixing and storage scales");
        expectTrue(linearTolerance(0.)==1e-9 && linearTolerance(1e-12)==1e-12, "explicit strict tolerance");
        for (double rhs : {0., 2.}) {
            const double limit = rhs==0. ? .125 : .25;
            expectTrue(relativeResidual(limit,rhs)==.125 && residualWithin(limit,rhs,.125), "norm boundary");
            expectTrue(!residualWithin(std::nextafter(limit,1.),rhs,.125), "above norm boundary");
            expectTrue(!residualWithin(std::numeric_limits<double>::quiet_NaN(),rhs,.125), "nonfinite norm");
        }
        testHumidityObservationNodes();
        const auto constants = makeConstants();
        std::ostringstream logs;
        TimingList timings;
        {
            VentilationNetwork vent;
            ThermalNetwork thermal;
            HumidityNetwork humidity;
            auto input = constants;
            input.ventilationTolerance = 5e-7;
            input.convergenceTolerance = 1e-4;
            input.couplingTemperatureTolerance = 0.;
            input.couplingHumidityTolerance = 0.;
            input.pressureCalc = true;
            input.moistEnthalpyEnabled = true;
            simulation::InnerCouplingContext wet{vent, thermal, humidity, input, logs, timings, "wet"};
            wet.refineCondensation();
            expectNear(wet.constants.ventilationTolerance, 5e-9, 0., "wet correction refines flow");
            expectNear(input.ventilationTolerance, 5e-7, 0., "next attempt retains input tolerance");
            expectNear(wet.constants.couplingHumidityTolerance, 1e-10, 0., "refine fallback X tolerance");
            wet.refineMoistureBoundary(1e-5, true);
            expectNear(wet.constants.couplingTemperatureTolerance, 1e-6, 0., "fan retains tighter temperature");
            wet.constants.couplingHumidityTolerance = 1e-12;
            wet.constants.ventilationTolerance = 1e-10;
            wet.refineCondensation();
            expectNear(wet.constants.ventilationTolerance, 1e-10, 0., "preserve stricter input");
            expectNear(wet.constants.couplingHumidityTolerance, 1e-12, 0., "preserve tighter X");
            input.pressureCalc = false;
            simulation::InnerCouplingContext fixed{vent, thermal, humidity, input, logs, timings, "fixed"};
            fixed.refineCondensation();
            expectNear(fixed.constants.ventilationTolerance, 5e-7, 0., "no pressure refinement");
            expectNear(fixed.constants.couplingTemperatureTolerance, 1e-6, 0., "enthalpy refinement without pressure");
            input.pressureCalc = true;
            input.moistEnthalpyEnabled = false;
            simulation::InnerCouplingContext dry{vent, thermal, humidity, input, logs, timings, "dry"};
            dry.refineCondensation();
            expectNear(dry.constants.ventilationTolerance, 5e-7, 0., "sensible solver unchanged");
            if (dry.changedBoundary != "condensation")
                throw std::runtime_error("sensible condensation boundary not marked");
            input.humidityCalc = true;
            input.ventilationMoistDensity = true;
            simulation::InnerCouplingContext moistDensity{vent, thermal, humidity, input, logs, timings, "moist density"};
            moistDensity.refineCondensation();
            expectNear(moistDensity.constants.ventilationTolerance, 5e-9, 0., "sensible moist density refines flow");
            expectNear(input.ventilationTolerance, 5e-7, 0., "density refinement local to attempt");
            if (moistDensity.changedBoundary != "condensation")
                throw std::runtime_error("moist density condensation boundary not marked");
        }

        // ------------------------------------------------------------------
        // disabled humidity_generation は 0
        // ------------------------------------------------------------------
        {
            auto src = makeNode("SRC", false, 0.0, 0.010);
            auto room = makeNode("ROOM", true, 100.0, 0.005);
            auto voidN = makeNode("VOID", false, 0.0, 0.0);
            std::vector<VertexProperties> nodes = {src, room, voidN};
            std::vector<EdgeProperties> vent = {
                makeVent("SRC->ROOM", "SRC", "ROOM", 0.0, 1.0e-4),
            };
            vent[0].current_enabled = false;
            std::vector<EdgeProperties> th;

            VentilationNetwork ventNet;
            ThermalNetwork thermal;
            HumidityNetwork humidity;
            ventNet.buildFromData(nodes, vent, constants, logs);
            thermal.buildFromData(nodes, th, vent, constants, logs);
            humidity.invalidateCaches();

            // enable=false の枝でも flow/gen を明示
            for (auto e : ventNet.getGraph().edges()) {
                ventNet.getGraph()[e].current_enabled = false;
                ventNet.getGraph()[e].current_humidity_generation = 1.0e-4;
                ventNet.getGraph()[e].flow_rate = 0.0;
            }

            const double xBefore = thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_x;
            const auto stats = core::humidity::updateHumidityIfEnabled(
                constants, ventNet, thermal.getGraph(), static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
                timings, "gen-disabled");
            expectTrue(stats.converged, "gen-disabled: converged");
            // 発湿なし・換気なし → 湿度はほぼ不変（容量ありで流入なし）
            expectNear(thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_x,
                       xBefore, 1e-12, "disabled humidity_generation does not change x");
        }

        // ------------------------------------------------------------------
        // disabled moisture_conductance は作用しない
        // ------------------------------------------------------------------
        {
            auto a = makeNode("A", true, 0.0, 0.010); // ゼロ容量
            a.moisture_capacity = 0.0;
            a.v = 0.0;
            auto b = makeNode("B", true, 0.0, 0.000);
            b.moisture_capacity = 0.0;
            b.v = 0.0;
            // 固定境界として calc_x=false の方が簡単だが、リンク無効なら両方保持
            std::vector<VertexProperties> nodes = {a, b};
            EdgeProperties link = makeMoistureLink("A-B", "A", "B", 0.05);
            link.current_enabled = false;
            std::vector<EdgeProperties> th = {link};
            std::vector<EdgeProperties> vent;

            VentilationNetwork ventNet;
            ThermalNetwork thermal;
            HumidityNetwork humidity;
            SimulationConstants c = constants;
            c.temperatureCalc = true; // thermal branches を読む
            ventNet.buildFromData(nodes, vent, c, logs);
            thermal.buildFromData(nodes, th, vent, c, logs);
            humidity.invalidateCaches();
            for (auto e : thermal.getGraph().edges()) {
                thermal.getGraph()[e].current_enabled = false;
                thermal.getGraph()[e].moisture_conductance = 0.05;
            }

            const double xA0 = thermal.getGraph()[thermal.getKeyToVertex().at("A")].current_x;
            const double xB0 = thermal.getGraph()[thermal.getKeyToVertex().at("B")].current_x;
            const auto stats = core::humidity::updateHumidityIfEnabled(
                c, ventNet, thermal.getGraph(), static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
                timings, "link-disabled");
            expectTrue(stats.converged, "link-disabled: converged");
            expectNear(thermal.getGraph()[thermal.getKeyToVertex().at("A")].current_x,
                       xA0, 1e-12, "disabled moisture link: A unchanged");
            expectNear(thermal.getGraph()[thermal.getKeyToVertex().at("B")].current_x,
                       xB0, 1e-12, "disabled moisture link: B unchanged");
        }

        // ------------------------------------------------------------------
        // ゼロ容量 + moisture link の定常既知解
        // (k)(xA - xB)=0 with fixed B -> xA = xB when only link? 
        // A calc_x, B fixed: k*(xA-xB)=0 => xA=xB
        // ------------------------------------------------------------------
        {
            auto a = makeNode("A", true, 0.0, 0.020);
            a.moisture_capacity = 0.0;
            auto b = makeNode("B", false, 0.0, 0.005);
            b.moisture_capacity = 0.0;
            std::vector<VertexProperties> nodes = {a, b};
            std::vector<EdgeProperties> th = {makeMoistureLink("A-B", "A", "B", 0.02)};
            std::vector<EdgeProperties> vent;
            SimulationConstants c = constants;
            c.temperatureCalc = true;

            VentilationNetwork ventNet;
            ThermalNetwork thermal;
            HumidityNetwork humidity;
            ventNet.buildFromData(nodes, vent, c, logs);
            thermal.buildFromData(nodes, th, vent, c, logs);
            humidity.invalidateCaches();

            const auto stats = core::humidity::updateHumidityIfEnabled(
                c, ventNet, thermal.getGraph(), static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
                timings, "zero-cap-link");
            expectTrue(stats.converged && stats.updated, "zero-cap-link: updated");
            expectNear(thermal.getGraph()[thermal.getKeyToVertex().at("A")].current_x,
                       0.005, 1e-10, "zero-cap + link: xA equals fixed xB");
        }

        // ------------------------------------------------------------------
        // ゼロ容量 + 発湿 + 排出の定常既知解
        // outSum*x - 0 = g  => x = g/outSum
        // ------------------------------------------------------------------
        {
            constexpr double rho = PhysicalConstants::DENSITY_DRY_AIR;
            constexpr double q = 0.1; // m3/s
            constexpr double g = 2.0e-4; // kg/s
            auto room = makeNode("ROOM", true, 0.0, 0.0);
            room.moisture_capacity = 0.0;
            room.v = 0.0;
            auto ext = makeNode("EXT", false, 0.0, 0.0);
            auto voidN = makeNode("VOID", false, 0.0, 0.0);
            std::vector<VertexProperties> nodes = {room, ext, voidN};
            std::vector<EdgeProperties> vent = {
                makeVent("VOID->ROOM", "VOID", "ROOM", 0.0, g),
                makeVent("ROOM->EXT", "ROOM", "EXT", q, 0.0),
            };
            // 供給空気湿度 0（VOID の x=0、流量0の gen 枝は流量なし）
            // 排出のみ outSum = rho*q, 流入なし, gen=g
            // (rho*q)*x = g => x = g/(rho*q)
            std::vector<EdgeProperties> th;
            SimulationConstants c = constants;

            VentilationNetwork ventNet;
            ThermalNetwork thermal;
            HumidityNetwork humidity;
            ventNet.buildFromData(nodes, vent, c, logs);
            thermal.buildFromData(nodes, th, vent, c, logs);
            humidity.invalidateCaches();
            for (auto e : ventNet.getGraph().edges()) {
                auto& ep = ventNet.getGraph()[e];
                if (ep.key.find("VOID") != std::string::npos) {
                    ep.flow_rate = 0.0;
                    ep.current_humidity_generation = g;
                } else {
                    ep.flow_rate = q;
                    ep.current_humidity_generation = 0.0;
                }
                ep.current_enabled = true;
            }

            const auto stats = core::humidity::updateHumidityIfEnabled(
                c, ventNet, thermal.getGraph(), static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
                timings, "zero-cap-gen");
            expectTrue(stats.converged && stats.updated, "zero-cap-gen: updated");
            const double expected = g / (rho * q);
            expectNear(thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_x,
                       expected, 1e-10, "zero-cap + gen + exhaust: x=g/(rho q)");
        }

        // ------------------------------------------------------------------
        // 特異系: 未収束時にグラフを変更しない
        // ゼロ容量ノードへ流入のみ・流出なし → diag=0 で分解失敗
        // ------------------------------------------------------------------
        {
            auto room = makeNode("ROOM", true, 0.0, 0.012);
            room.moisture_capacity = 0.0;
            room.v = 0.0;
            auto ext = makeNode("EXT", false, 0.0, 0.010);
            std::vector<VertexProperties> nodes = {room, ext};
            std::vector<EdgeProperties> vent = {
                makeVent("EXT->ROOM", "EXT", "ROOM", 0.1, 0.0),
            };
            std::vector<EdgeProperties> th;
            VentilationNetwork ventNet;
            ThermalNetwork thermal;
            HumidityNetwork humidity;
            ventNet.buildFromData(nodes, vent, constants, logs);
            thermal.buildFromData(nodes, th, vent, constants, logs);
            humidity.invalidateCaches();
            for (auto e : ventNet.getGraph().edges()) {
                ventNet.getGraph()[e].flow_rate = 0.1;
                ventNet.getGraph()[e].current_enabled = true;
            }

            const double xBefore = thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_x;
            const auto stats = core::humidity::updateHumidityIfEnabled(
                constants, ventNet, thermal.getGraph(), static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
                timings, "singular");
            expectTrue(!stats.converged, "singular: not converged");
            expectTrue(!stats.updated, "singular: not updated");
            expectNear(thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_x,
                       xBefore, 0.0, "singular: graph unchanged");
        }

        // ------------------------------------------------------------------
        // ゼロ容量 + 発湿のみ（流出なし）→ 有限定常解なし → 未収束・グラフ不変
        // ------------------------------------------------------------------
        {
            constexpr double g = 1.0e-4;
            auto room = makeNode("ROOM", true, 0.0, 0.008);
            room.moisture_capacity = 0.0;
            room.v = 0.0;
            auto voidN = makeNode("VOID", false, 0.0, 0.0);
            std::vector<VertexProperties> nodes = {room, voidN};
            std::vector<EdgeProperties> vent = {
                makeVent("VOID->ROOM", "VOID", "ROOM", 0.0, g),
            };
            std::vector<EdgeProperties> th;
            VentilationNetwork ventNet;
            ThermalNetwork thermal;
            HumidityNetwork humidity;
            ventNet.buildFromData(nodes, vent, constants, logs);
            thermal.buildFromData(nodes, th, vent, constants, logs);
            humidity.invalidateCaches();
            for (auto e : ventNet.getGraph().edges()) {
                ventNet.getGraph()[e].flow_rate = 0.0;
                ventNet.getGraph()[e].current_humidity_generation = g;
                ventNet.getGraph()[e].current_enabled = true;
            }

            const double xBefore = thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_x;
            const auto stats = core::humidity::updateHumidityIfEnabled(
                constants, ventNet, thermal.getGraph(),
                static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
                timings, "zero-cap-gen-only");
            expectTrue(!stats.converged, "zero-cap-gen-only: not converged");
            expectTrue(!stats.updated, "zero-cap-gen-only: not updated");
            expectNear(thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_x,
                       xBefore, 0.0, "zero-cap-gen-only: graph unchanged");
        }

        // ------------------------------------------------------------------
        // 同一 Graph オブジェクト・同規模再構築でも topologyRevision でキャッシュ無効化
        // （humidity.invalidateCaches() を呼ばない）
        // ------------------------------------------------------------------
        {
            SimulationConstants c = constants;
            c.temperatureCalc = true;
            auto a1 = makeNode("A", true, 0.0, 0.020);
            a1.moisture_capacity = 0.0;
            auto b1 = makeNode("B", false, 0.0, 0.005);
            b1.moisture_capacity = 0.0;
            std::vector<VertexProperties> nodes1 = {a1, b1};
            std::vector<EdgeProperties> th1 = {makeMoistureLink("A-B", "A", "B", 0.02)};
            std::vector<EdgeProperties> vent;

            VentilationNetwork ventNet;
            ThermalNetwork thermal;
            HumidityNetwork humidity;
            ventNet.buildFromData(nodes1, vent, c, logs);
            thermal.buildFromData(nodes1, th1, vent, c, logs);
            // 明示 invalidate なしで初回実行 → キャッシュ構築
            {
                const auto stats = core::humidity::updateHumidityIfEnabled(
                    c, ventNet, thermal.getGraph(),
                    static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
                    timings, "cache-rev-1");
                expectTrue(stats.converged && stats.updated, "cache-rev-1: updated");
                expectNear(thermal.getGraph()[thermal.getKeyToVertex().at("A")].current_x,
                           0.005, 1e-10, "cache-rev-1: xA");
            }
            const auto rev1 = thermal.getTopologyRevision();

            // 同数ノード・枝だがキーを入れ替え、固定境界湿度を変える
            auto a2 = makeNode("A", true, 0.0, 0.030);
            a2.moisture_capacity = 0.0;
            auto b2 = makeNode("B", false, 0.0, 0.015);
            b2.moisture_capacity = 0.0;
            std::vector<VertexProperties> nodes2 = {a2, b2};
            std::vector<EdgeProperties> th2 = {makeMoistureLink("A-B", "A", "B", 0.02)};
            ventNet.buildFromData(nodes2, vent, c, logs);
            thermal.buildFromData(nodes2, th2, vent, c, logs);
            expectTrue(thermal.getTopologyRevision() != rev1, "cache-rev: topologyRevision bumps");
            // humidity.invalidateCaches() を呼ばない — revision で検出されること
            {
                const auto stats = core::humidity::updateHumidityIfEnabled(
                    c, ventNet, thermal.getGraph(),
                    static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
                    timings, "cache-rev-2");
                expectTrue(stats.converged && stats.updated, "cache-rev-2: updated");
                expectNear(thermal.getGraph()[thermal.getKeyToVertex().at("A")].current_x,
                           0.015, 1e-10, "cache-rev-2: uses rebuilt graph, not stale cache");
            }
        }

        // ------------------------------------------------------------------
        // 負風量の湿度移流（向き反転）
        // ------------------------------------------------------------------
        {
            auto src = makeNode("SRC", false, 0.0, 0.010);
            auto room = makeNode("ROOM", true, 100.0, 0.0);
            auto ext = makeNode("EXT", false, 0.0, 0.0);
            std::vector<VertexProperties> nodes = {src, room, ext};
            // ROOM->SRC に負流量 = SRC->ROOM 正流量
            std::vector<EdgeProperties> vent = {
                makeVent("ROOM->SRC", "ROOM", "SRC", -0.1, 0.0),
                makeVent("ROOM->EXT", "ROOM", "EXT", 0.1, 0.0),
            };
            std::vector<EdgeProperties> th;
            VentilationNetwork ventNet;
            ThermalNetwork thermal;
            HumidityNetwork humidity;
            ventNet.buildFromData(nodes, vent, constants, logs);
            thermal.buildFromData(nodes, th, vent, constants, logs);
            humidity.invalidateCaches();
            for (auto e : ventNet.getGraph().edges()) {
                auto& ep = ventNet.getGraph()[e];
                if (ep.key.find("SRC") != std::string::npos) ep.flow_rate = -0.1;
                else ep.flow_rate = 0.1;
                ep.current_enabled = true;
            }

            const auto stats = core::humidity::updateHumidityIfEnabled(
                constants, ventNet, thermal.getGraph(), static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
                timings, "neg-flow");
            expectTrue(stats.converged && stats.updated, "neg-flow: updated");
            // 1ステップで SRC 湿度側へ寄る（完全平衡ではない）
            expectTrue(thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_x > 0.0,
                       "neg-flow: room humidity increases from SRC");
        }

        // ------------------------------------------------------------------
        // runDecoupledHumidityStep / runInnerCoupling が HumidityNotConverged を送出
        // ------------------------------------------------------------------
        {
            constexpr double g = 1.0e-4;
            auto room = makeNode("ROOM", true, 0.0, 0.008);
            room.moisture_capacity = 0.0;
            room.v = 0.0;
            auto voidN = makeNode("VOID", false, 0.0, 0.0);
            std::vector<VertexProperties> nodes = {room, voidN};
            std::vector<EdgeProperties> vent = {
                makeVent("VOID->ROOM", "VOID", "ROOM", 0.0, g),
            };
            std::vector<EdgeProperties> th;

            auto setupNetworks = [&](VentilationNetwork& ventNet, ThermalNetwork& thermal,
                                     HumidityNetwork& humidity, const SimulationConstants& c) {
                ventNet.buildFromData(nodes, vent, c, logs);
                thermal.buildFromData(nodes, th, vent, c, logs);
                humidity.invalidateCaches();
                for (auto e : ventNet.getGraph().edges()) {
                    ventNet.getGraph()[e].flow_rate = 0.0;
                    ventNet.getGraph()[e].current_humidity_generation = g;
                    ventNet.getGraph()[e].current_enabled = true;
                }
            };

            // 非連成経路
            {
                SimulationConstants c = constants;
                c.humidityCalc = true;
                c.moistureCouplingEnabled = false;
                c.pressureCalc = false;
                c.temperatureCalc = false;
                VentilationNetwork ventNet;
                ThermalNetwork thermal;
                HumidityNetwork humidity;
                setupNetworks(ventNet, thermal, humidity, c);
                const double xBefore =
                    thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_x;

                simulation::InnerCouplingContext ctx{
                    ventNet, thermal, humidity, c, logs, timings, "decoupled-hum-fail"};
                const auto initial =
                    simulation::detail::captureTimestepInitialState(thermal, c.humidityCalc);
                bool threw = false;
                try {
                    simulation::runDecoupledHumidityStep(ctx, initial, 0);
                } catch (const simulation::Error& e) {
                    threw = true;
                    expectTrue(e.code() == simulation::ErrorCode::HumidityNotConverged,
                               "decoupled: HumidityNotConverged code");
                    expectTrue(std::string(simulation::toErrorCodeString(e.code())) ==
                                   "humidity_not_converged",
                               "decoupled: api error string");
                }
                expectTrue(threw, "decoupled: must throw");
                expectNear(thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_x,
                           xBefore, 0.0, "decoupled: graph unchanged");
            }

            // 連成経路（湿気のみでも内側ループで湿気ソルバが走る）
            {
                SimulationConstants c = constants;
                c.humidityCalc = true;
                c.moistureCouplingEnabled = true;
                c.pressureCalc = false;
                c.temperatureCalc = false;
                c.logVerbosity = 1; // 停止ログ経路も通す
                VentilationNetwork ventNet;
                ThermalNetwork thermal;
                HumidityNetwork humidity;
                setupNetworks(ventNet, thermal, humidity, c);
                const double xBefore =
                    thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_x;

                simulation::InnerCouplingContext ctx{
                    ventNet, thermal, humidity, c, logs, timings, "coupled-hum-fail", nullptr};
                const auto initial =
                    simulation::detail::captureTimestepInitialState(thermal, c.humidityCalc);
                CoupledStepData step;
                int totalIterations = 0;
                simulation::detail::SeparatedHeatSources heatSources;
                bool threw = false;
                try {
                    simulation::runInnerCoupling(ctx, true, 0, initial, step, totalIterations,
                                                 heatSources, /*forceMinTwo=*/true);
                } catch (const simulation::Error& e) {
                    threw = true;
                    expectTrue(e.code() == simulation::ErrorCode::HumidityNotConverged,
                               "coupled: HumidityNotConverged code");
                    expectTrue(std::string(simulation::toErrorCodeString(e.code())) ==
                                   "humidity_not_converged",
                               "coupled: api error string");
                }
                expectTrue(threw, "coupled: must throw");
                expectNear(thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_x,
                           xBefore, 0.0, "coupled: graph unchanged");
                expectTrue(logs.str().find("ソルバ未収束(停止)") != std::string::npos,
                           "coupled: stop log message");
            }
        }

        // ------------------------------------------------------------------
        // restoreMoisture: 除湿中の吹出境界だけは戻さない
        // ------------------------------------------------------------------
        {
            auto room = makeNode("ROOM", true, 50.0, 0.010);
            auto ac = makeNode("AC", false, 0.0, 0.010);
            ac.type = "aircon";
            std::vector<VertexProperties> nodes = {room, ac};
            std::vector<EdgeProperties> vent = {
                makeVent("ROOM->AC", "ROOM", "AC", 0.10),
                makeVent("AC->ROOM", "AC", "ROOM", 0.10),
            };
            std::vector<EdgeProperties> th;

            VentilationNetwork ventNet;
            ThermalNetwork thermal;
            ventNet.buildFromData(nodes, vent, constants, logs);
            thermal.buildFromData(nodes, th, vent, constants, logs);

            auto& tG = thermal.getGraph();
            const auto vRoom = thermal.getKeyToVertex().at("ROOM");
            const auto vAc = thermal.getKeyToVertex().at("AC");
            const size_t nV = static_cast<size_t>(tG.vertexCount());
            std::vector<double> xPrev(nV, 0.0);
            xPrev[static_cast<size_t>(vRoom)] = 0.010;
            xPrev[static_cast<size_t>(vAc)] = 0.010;

            // Active cooling owns a fixed boundary; OFF/heating are unknowns.
            tG[vAc].on = true;
            tG[vAc].current_mode = AirconRequestedMode::Cooling;
            tG[vAc].aircon_moisture_removal_kg_s = 0.001;
            tG[vRoom].current_x = 0.011;
            tG[vAc].current_x = 0.006;
            ventNet.getGraph()[ventNet.getKeyToVertex().at("AC")].current_x = 0.006;

            const auto ventRoom = ventNet.getKeyToVertex().at("ROOM");
            const simulation::detail::TimestepInitialState initial{xPrev, std::vector<double>(nV, 0.007)};
            tG[vRoom].current_w = 0.009;
            initial.restoreMoisture(tG, ventNet, true);
            expectNear(tG[vRoom].current_x, 0.011, 0., "coupled solve retains trial X");
            expectNear(tG[vRoom].current_w, 0.007, 0., "coupled solve resets material history");
            tG[vAc].current_w = 0.005;
            initial.restoreMoisture(tG, ventNet, false);
            expectNear(tG[vAc].current_w, 0.007, 0., "boundary W restored independently of X");

            expectNear(tG[vRoom].current_x, 0.010, 0.0,
                       "unknown room x restored to timestep initial");
            expectNear(tG[vAc].current_x, 0.006, 0.0,
                       "aircon supplyX boundary must NOT be restored");
            expectNear(ventNet.getGraph()[ventNet.getKeyToVertex().at("AC")].current_x, 0.006, 0.0,
                       "vent-side aircon supplyX must NOT be restored");
            expectNear(tG[vRoom].current_w, 0.007, 0., "X restore leaves material history alone");
            expectNear(ventNet.getGraph()[ventRoom].current_x, 0.010, 0., "restored X is shared");
            simulation::detail::relaxHumidityByVertex(tG, ventNet, {{vRoom,0.008},{vAc,0.010}}, 0.5);
            expectNear(tG[vRoom].current_w, 0.009, 1e-15, "relaxed humidity updates W");
            expectNear(ventNet.getGraph()[ventRoom].current_x, tG[vRoom].current_w, 0., "relaxed X is shared");
            expectNear(tG[vAc].current_x, 0.006, 0., "no relaxation of controlled supply");
            tG[vAc].current_mode = AirconRequestedMode::Heating;
            initial.restoreMoisture(tG, ventNet, false);
            expectNear(tG[vAc].current_x, 0.010, 0.0,
                       "heating mixing unknown is restored with the room");
        }

        // 停止中の大風量還気は、初期吹出湿度が0でも混合未知数として同時に解く。
        // 同一室循環なら正味は打ち消し、室湿度は外気側へ上昇する。
        {
            auto room = makeNode("ROOM", true, 50.0, 0.005);
            auto out = makeNode("OUT", false, 0.0, 0.015);
            auto ac = makeNode("AC", false, 0.0, 0.0);
            ac.type = "aircon";
            ac.on = false;
            ac.current_mode = AirconRequestedMode::Off;
            ac.in_node = "ROOM";
            std::vector<VertexProperties> nodes = {room, out, ac};
            std::vector<EdgeProperties> vent = {
                makeVent("OUT->ROOM", "OUT", "ROOM", 0.01),
                makeVent("ROOM->AC", "ROOM", "AC", 0.30),
                makeVent("AC->ROOM", "AC", "ROOM", 0.30),
            };
            std::vector<EdgeProperties> th;
            SimulationConstants c = constants;

            VentilationNetwork ventNet;
            ThermalNetwork thermal;
            HumidityNetwork humidity;
            ventNet.buildFromData(nodes, vent, c, logs);
            thermal.buildFromData(nodes, th, vent, c, logs);
            humidity.invalidateCaches();

            const auto stats = core::humidity::updateHumidityIfEnabled(
                c, ventNet, thermal.getGraph(),
                static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
                timings, "passthrough-ac");
            expectTrue(stats.converged && stats.updated, "passthrough-ac humidity converged");
            const double xRoom =
                thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_x;
            // 同一室循環は正味ゼロ。外気で上がり、初期吹出湿度0には引かれない。
            if (!(xRoom > 0.005) || !(xRoom < 0.015 + 1e-3)) {
                std::ostringstream oss;
                oss << "passthrough AC humidity lock check failed: xRoom=" << xRoom;
                throw std::runtime_error(oss.str());
            }
        }

        // 除湿中（supplyX << inlet）の空調枝は湿度境界として残す
        {
            auto room = makeNode("ROOM", true, 50.0, 0.012);
            auto ac = makeNode("AC", false, 0.0, 0.004);
            ac.type = "aircon";
            ac.on = true;
            ac.current_mode = AirconRequestedMode::Cooling;
            ac.aircon_moisture_removal_kg_s = 0.001; // Explicit active dehumidification boundary.
            ac.in_node = "ROOM";
            std::vector<VertexProperties> nodes = {room, ac};
            std::vector<EdgeProperties> vent = {
                makeVent("ROOM->AC", "ROOM", "AC", 0.20),
                makeVent("AC->ROOM", "AC", "ROOM", 0.20),
            };
            std::vector<EdgeProperties> th;
            SimulationConstants c = constants;

            VentilationNetwork ventNet;
            ThermalNetwork thermal;
            HumidityNetwork humidity;
            ventNet.buildFromData(nodes, vent, c, logs);
            thermal.buildFromData(nodes, th, vent, c, logs);
            humidity.invalidateCaches();

            const auto stats = core::humidity::updateHumidityIfEnabled(
                c, ventNet, thermal.getGraph(),
                static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
                timings, "dehumid-ac");
            expectTrue(stats.converged && stats.updated, "dehumid-ac humidity converged");
            const double xRoom =
                thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_x;
            expectTrue(xRoom < 0.012 - 1e-4, "active supplyX BC still dehumidifies room");
            expectTrue(xRoom > 0.004 - 1e-6, "room stays above supplyX");
        }

        // ------------------------------------------------------------------
        // HEATING ON は混合未知数（過乾燥しない）／除湿中の COOLING ON は固定境界
        // ------------------------------------------------------------------
        {
            auto room = makeNode("ROOM", true, 50.0, 0.010);
            auto out = makeNode("OUT", false, 0.0, 0.015);
            auto ac = makeNode("AC", false, 0.0, 0.00005); // 残留した極小 supplyX
            ac.type = "aircon";
            ac.on = true;
            ac.current_mode = AirconRequestedMode::Heating;
            ac.in_node = "ROOM";
            std::vector<VertexProperties> nodes = {room, out, ac};
            std::vector<EdgeProperties> vent = {
                makeVent("OUT->ROOM", "OUT", "ROOM", 0.05),
                makeVent("ROOM->AC", "ROOM", "AC", 0.30),
                makeVent("AC->ROOM", "AC", "ROOM", 0.30),
            };
            std::vector<EdgeProperties> th;
            SimulationConstants c = constants;

            VentilationNetwork ventNet;
            ThermalNetwork thermal;
            HumidityNetwork humidity;
            ventNet.buildFromData(nodes, vent, c, logs);
            thermal.buildFromData(nodes, th, vent, c, logs);
            humidity.invalidateCaches();

            const auto vRoom = thermal.getKeyToVertex().at("ROOM");
            std::vector<double> xN(static_cast<size_t>(thermal.getGraph().vertexCount()), 0.0);
            for (auto v : thermal.getGraph().vertices()) {
                xN[static_cast<size_t>(v)] = thermal.getGraph()[v].current_x;
            }

            const auto s1 = core::humidity::updateHumidityIfEnabled(
                c, ventNet, thermal.getGraph(),
                static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
                timings, "heating-no-dry", &xN);
            expectTrue(s1.converged && s1.updated, "heating humidity solve");
            const double xRoom = thermal.getGraph()[vRoom].current_x;
            expectTrue(std::isfinite(xRoom), "HEATING humidity finite");
            expectTrue(xRoom > 0.0105, "HEATING must not dry room after inlet passthrough");
        }

        // 異室回路（ホール→空調→出口→室→ホール）では暖房中も湿気が回る。
        // 枝を切ると出口絶対湿度が 0 に落ち、ホールに水分が残る。
        {
            auto hall = makeNode("HALL", true, 30.0, 0.015);
            auto room = makeNode("ROOM", true, 30.0, 0.005);
            auto outlet = makeNode("OUTLET", true, 2.0, 0.005);
            auto ac = makeNode("AC", false, 0.0, 0.0);
            ac.type = "aircon";
            ac.on = true;
            ac.current_mode = AirconRequestedMode::Heating;
            ac.in_node = "HALL";
            std::vector<VertexProperties> nodes = {hall, room, outlet, ac};
            std::vector<EdgeProperties> vent = {
                makeVent("HALL->AC", "HALL", "AC", 0.05),
                makeVent("AC->OUTLET", "AC", "OUTLET", 0.05),
                makeVent("OUTLET->ROOM", "OUTLET", "ROOM", 0.05),
                makeVent("ROOM->HALL", "ROOM", "HALL", 0.05),
            };
            std::vector<EdgeProperties> th;
            SimulationConstants c = constants;

            VentilationNetwork ventNet;
            ThermalNetwork thermal;
            HumidityNetwork humidity;
            ventNet.buildFromData(nodes, vent, c, logs);
            thermal.buildFromData(nodes, th, vent, c, logs);
            humidity.invalidateCaches();

            const auto stats = core::humidity::updateHumidityIfEnabled(
                c, ventNet, thermal.getGraph(),
                static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
                timings, "heating-cross-room");
            expectTrue(stats.converged && stats.updated, "heating cross-room humidity converged");
            const auto& g = thermal.getGraph();
            const double xHall = g[thermal.getKeyToVertex().at("HALL")].current_x;
            const double xRoom = g[thermal.getKeyToVertex().at("ROOM")].current_x;
            const double xOutlet = g[thermal.getKeyToVertex().at("OUTLET")].current_x;
            expectTrue(std::isfinite(xHall) && std::isfinite(xRoom) && std::isfinite(xOutlet),
                       "heating cross-room humidity finite");
            expectTrue(xOutlet > 0.01, "AC outlet must not collapse toward dry air");
            expectTrue(xRoom > 0.005 + 1e-4, "supply rooms must receive hall moisture");
            expectTrue(xHall < 0.015 - 1e-5, "hall must export moisture through the AC path");
        }

        {
            auto room = makeNode("ROOM", true, 50.0, 0.012);
            auto ac = makeNode("AC", false, 0.0, 0.004);
            ac.type = "aircon";
            ac.on = true;
            ac.current_mode = AirconRequestedMode::Cooling;
            ac.aircon_moisture_removal_kg_s = 0.001; // Explicit active dehumidification boundary.
            ac.in_node = "ROOM";
            std::vector<VertexProperties> nodes = {room, ac};
            std::vector<EdgeProperties> vent = {
                makeVent("ROOM->AC", "ROOM", "AC", 0.20),
                makeVent("AC->ROOM", "AC", "ROOM", 0.20),
            };
            std::vector<EdgeProperties> th;
            SimulationConstants c = constants;
            VentilationNetwork ventNet;
            ThermalNetwork thermal;
            HumidityNetwork humidity;
            ventNet.buildFromData(nodes, vent, c, logs);
            thermal.buildFromData(nodes, th, vent, c, logs);
            humidity.invalidateCaches();
            const auto stats = core::humidity::updateHumidityIfEnabled(
                c, ventNet, thermal.getGraph(),
                static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
                timings, "cooling-dehumid");
            expectTrue(stats.converged && stats.updated, "cooling dehumid humidity converged");
            const double xRoom =
                thermal.getGraph()[thermal.getKeyToVertex().at("ROOM")].current_x;
            expectTrue(xRoom < 0.012 - 1e-4, "COOLING supplyX BC still dehumidifies room");
        }

        // ------------------------------------------------------------------
        // 同一 source→target の複数換気枝は inflow を合算する
        // （連鎖展開で 台所→LD が小流量+大流量の2本になるケース。先頭だけ拾うと
        //  LD→台所 の大流量流出だけが残り、LD/外 ≈ Qout/(Qout+Qrecirc) にロックする）
        // ------------------------------------------------------------------
        {
            auto ld = makeNode("LD", true, 80.0, 0.0);
            auto kit = makeNode("KIT", true, 40.0, 0.0);
            auto out = makeNode("OUT", false, 0.0, 0.010);
            std::vector<VertexProperties> nodes = {ld, kit, out};
            std::vector<EdgeProperties> vent = {
                makeVent("OUT->LD", "OUT", "LD", 0.011111),
                makeVent("OUT->KIT", "OUT", "KIT", 0.005556),
                makeVent("LD->KIT", "LD", "KIT", 1.388889),
                makeVent("KIT->LD(01)", "KIT", "LD", 0.005556),
                makeVent("KIT->LD(02)", "KIT", "LD", 1.388889),
                makeVent("LD->HALL", "LD", "OUT", 0.016667), // 簡易排気先=外気
            };
            std::vector<EdgeProperties> th;
            SimulationConstants c = constants;

            VentilationNetwork ventNet;
            ThermalNetwork thermal;
            HumidityNetwork humidity;
            ventNet.buildFromData(nodes, vent, c, logs);
            thermal.buildFromData(nodes, th, vent, c, logs);
            humidity.invalidateCaches();

            const auto vLd = thermal.getKeyToVertex().at("LD");
            double xLd = 0.0;
            for (int step = 0; step < 48; ++step) {
                std::vector<double> xN(static_cast<size_t>(thermal.getGraph().vertexCount()), 0.0);
                for (auto v : thermal.getGraph().vertices()) {
                    xN[static_cast<size_t>(v)] = thermal.getGraph()[v].current_x;
                }
                const auto stats = core::humidity::updateHumidityIfEnabled(
                    c, ventNet, thermal.getGraph(),
                    static_cast<const ThermalNetwork&>(thermal).nodeStateView(), humidity,
                    timings, "parallel-inflow", &xN);
                expectTrue(stats.converged && stats.updated, "parallel-inflow humidity solve");
                xLd = thermal.getGraph()[vLd].current_x;
            }
            // バグ時は ≈0.008*x_out。合算後は外気近傍へ回復する。
            expectTrue(xLd > 0.008, "parallel KIT->LD inflows must not lock LD near dry dilution");
            expectTrue(xLd > 0.007, "LD humidity should approach outdoor scale");
            expectNear(xLd, 0.010, 0.003, "LD near outdoor after parallel-inflow fix");
        }

        std::cout << "[OK] all tests passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] " << e.what() << "\n";
        return 1;
    }
}
