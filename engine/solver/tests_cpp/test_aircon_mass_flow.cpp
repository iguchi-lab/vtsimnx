// 空調の処理熱量・潜熱・電力の推定を、移流と同じ質量流量 ṁ=ρ0·q·advection_density_ratio で数える（#155）。
#include "aircon_test_support.h"

using namespace aircon_test;

namespace {

constexpr double kRho0 = archenv::DENSITY_DRY_AIR;
constexpr double kCp = archenv::SPECIFIC_HEAT_AIR;
constexpr double kFlow = 0.1;  // [m3/s]

double density(double t) {
    return archenv::STANDARD_ATMOSPHERIC_PRESSURE / (287.055 * (t + 273.15));
}

EdgeProperties advection(const std::string& source, const std::string& target, double flow, double ratio,
                         const std::string& id) {
    EdgeProperties e{};
    e.key = e.unique_id = "advection_" + id;
    e.type = "advection";
    e.source = source;
    e.target = target;
    e.flow_rate = flow;
    e.advection_density_ratio = ratio;
    e.current_enabled = true;
    return e;
}

struct Outputs {
    double heat = 0.0;
    double signedHeat = 0.0;
    double sensible = 0.0;
    double latent = 0.0;
    double flow = 0.0;
    double vInner = 0.0;
    double qs = 0.0;
};

Outputs evaluate(TwoAirconFixture& f) {
    Outputs o;
    o.heat = f.controller.calculateHeatCapacity(f.thermal, "cooling", "IN", "B", f.flowRates);
    o.signedHeat = f.controller.calculateSignedProcessedHeat(f.thermal, "IN", "B", f.flowRates);
    o.sensible = f.controller.collectAirconDataValues(f.thermal, f.flowRates, "sensibleHeatCapacity")[1];
    o.latent = f.controller.collectAirconDataValues(f.thermal, f.flowRates, "latentHeatCapacity")[1];
    o.flow = f.controller.collectAirconDataValues(f.thermal, f.flowRates, "flow")[1];
    f.history.clear();
    (void)f.controller.calculatePowerValues(f.thermal, f.flowRates, std::cout);
    if (!f.history.empty()) {
        o.vInner = f.history.back().input.V_inner;
        o.qs = f.history.back().input.Q_S;
    }
    return o;
}

void setCooling(TwoAirconFixture& f, double tIn, double tOut) {
    auto& b = f.thermal.getNode("B");
    b.on = true;
    b.current_mode = AirconRequestedMode::Cooling;
    b.current_t = tOut;
    b.ac_spec = nlohmann::json{{"latent_method", "rh95"}};
    f.thermal.getNode("IN").current_t = tIn;
    f.thermal.getNode("IN").current_x = 0.016;
}

} // namespace

int main() {
    const double tIn = 27.5, tOut = 15.0;
    const double ratio = density(tIn) / kRho0;

    // 移流枝が無い（従来の単体試験の形）と比 1 の移流枝は、ビット単位で同じ結果になる。
    {
        TwoAirconFixture bare;
        setCooling(bare, tIn, tOut);
        const auto base = evaluate(bare);

        TwoAirconFixture unit;
        setCooling(unit, tIn, tOut);
        unit.thermal.addEdge(advection("IN", "B", kFlow, 1.0, "ret"));
        unit.thermal.addEdge(advection("B", "IN", kFlow, 1.0, "sup"));
        const auto same = evaluate(unit);
        expectTrue(base.heat == same.heat && base.signedHeat == same.signedHeat &&
                       base.sensible == same.sensible && base.latent == same.latent &&
                       base.vInner == same.vInner && base.qs == same.qs && base.flow == same.flow,
                   "ratio 1 must be bit-identical to the volume path");
        expectNear(base.heat, kRho0 * kCp * kFlow * (tIn - tOut), 1e-9, "volume heat = rho0 cp q dT");
        expectTrue(base.latent > 0.0, "rh95 cooling removes water");
    }

    // "mass" の吸込ファン枝（ρ(T_吸込)/ρ0）: 熱・潜熱・電力の入力風量が ṁ に揃い、実風量の出力は q のまま。
    {
        TwoAirconFixture bare;
        setCooling(bare, tIn, tOut);
        const auto base = evaluate(bare);

        TwoAirconFixture f;
        setCooling(f, tIn, tOut);
        f.thermal.addEdge(advection("IN", "B", kFlow, ratio, "ret"));
        f.thermal.addEdge(advection("B", "IN", kFlow, 1.0, "sup"));
        expectNear(aircon::network_utils::getAirconProcessMassFlowRatio(f.thermal, "IN", "B"), ratio, 0.0,
                   "return branch ratio is used first");
        const auto o = evaluate(f);
        const double mDot = density(tIn) * kFlow;
        const double expected = mDot * kCp * (tIn - tOut);
        expectNear(o.heat, expected, 1e-12 * expected, "heat capacity = mDot cp dT");
        expectNear(o.signedHeat, -expected, 1e-12 * expected, "signed heat = -mDot cp dT");
        expectNear(o.sensible, expected, 1e-12 * expected, "aircon_sensible_heat = mDot cp dT");
        expectNear(o.qs, expected, 1e-12 * expected, "COP model receives mDot-based Q_S");
        expectNear(o.vInner, kFlow * ratio, 1e-15, "COP model receives standard-air flow mDot/rho0");
        expectNear(o.latent, base.latent * ratio, 1e-12 * base.latent, "latent scales with mDot");
        expectNear(o.flow, kFlow, 0.0, "aircon_flow stays the actual volume flow");
        expectTrue(std::abs(o.heat / base.heat - 1.0) > 0.02, "cooling at 27.5 C differs by about -2.2%");
    }

    // 還気枝が無いときは吹出枝（aircon→in）の比を使う。
    {
        TwoAirconFixture f;
        setCooling(f, tIn, tOut);
        f.flowRates.erase({"IN", "B"});
        f.flowRates[{"B", "IN"}] = kFlow;
        f.thermal.addEdge(advection("B", "IN", kFlow, 0.97, "sup"));
        expectNear(aircon::network_utils::getAirconProcessMassFlowRatio(f.thermal, "IN", "B"), 0.97, 0.0,
                   "supply-only branch ratio");
        const double heat = f.controller.calculateHeatCapacity(f.thermal, "cooling", "IN", "B", f.flowRates);
        expectNear(heat, kRho0 * 0.97 * kFlow * kCp * (tIn - tOut), 1e-9, "supply-only heat uses its ratio");
    }

    // 同じ向きの並列枝は流量で重み付けする（FlowRateMap が流量を合算するのと同じ）。
    {
        TwoAirconFixture f;
        setCooling(f, tIn, tOut);
        f.thermal.addEdge(advection("IN", "B", 0.03, 1.0, "fixed"));
        f.thermal.addEdge(advection("IN", "B", 0.07, ratio, "fan"));
        const double expected = (0.03 * 1.0 + 0.07 * ratio) / 0.1;
        expectNear(aircon::network_utils::getAirconProcessMassFlowRatio(f.thermal, "IN", "B"), expected, 1e-15,
                   "parallel branches are flow weighted");
    }

    // Parallel streams may cancel in the signed pressure output. Only
    // flow into the coil transports inlet enthalpy, in either orientation.
    {
        TwoAirconFixture f;
        setCooling(f, tIn, tOut);
        f.flowRates[{"IN", "B"}] = 0.;
        f.flowRates[{"B", "IN"}] = 0.;
        f.thermal.addEdge(advection("IN", "B", .06, .95, "return"));
        f.thermal.addEdge(advection("IN", "B", -.06, 1.07, "back"));
        f.thermal.addEdge(advection("B", "IN", -.04, 1.02, "reverse"));
        f.thermal.addEdge(advection("B", "IN", .04, .97, "supply"));
        auto disabled = advection("IN", "B", .2, .9, "disabled");
        disabled.current_enabled = false;
        f.thermal.addEdge(disabled);
        const auto o = evaluate(f);
        const double equivalent = .06*.95 + .04*1.02;
        const double heat = kRho0 * equivalent * kCp * (tIn - tOut);
        expectNear(o.flow, .1, 1e-15, "gross inlet volume excludes outflows and disabled branches");
        expectNear(o.vInner, equivalent, 1e-15, "COP uses the two incoming dry-air masses");
        expectNear(o.heat, heat, 1e-9, "cooling capacity uses inlet enthalpy flux");
        expectNear(o.signedHeat, -heat, 1e-9, "signed and unsigned load agree");
        expectNear(o.sensible, heat, 1e-9, "sensible output matches equipment");
    }

    // 枝・節点が無い・流量 0 では 1。
    {
        TwoAirconFixture f;
        for (const char* missing : {"", "NOPE"}) {
            expectNear(f.controller.calculateHeatCapacity(f.thermal, "cooling", missing, "B", f.flowRates),
                       0., 0., "missing inlet gives zero capacity");
            expectNear(f.controller.calculateSignedProcessedHeat(f.thermal, "IN", missing, f.flowRates),
                       0., 0., "missing coil gives zero signed heat");
        }
        expectNear(aircon::network_utils::getAirconProcessMassFlowRatio(f.thermal, "IN", "B"), 1.0, 0.0,
                   "no advection branch");
        expectNear(aircon::network_utils::getAirconProcessMassFlowRatio(f.thermal, "", "B"), 1.0, 0.0,
                   "empty in_node");
        expectNear(aircon::network_utils::getAirconProcessMassFlowRatio(f.thermal, "NOPE", "B"), 1.0, 0.0,
                   "unknown in_node");
        f.thermal.addEdge(advection("IN", "B", 0.0, ratio, "zero"));
        expectNear(aircon::network_utils::getAirconProcessMassFlowRatio(f.thermal, "IN", "B"), 1.0, 0.0,
                   "zero flow");
    }

    return finish();
}
