#include "hrv/hrv_controller.h"

#include "core/thermal/thermal_moist_air.h"
#include "aircon/aircon_saturation.h"
#include "archenv/include/archenv.h"

#include <algorithm>
#include <cmath>
#include <tuple>

#include <boost/range/iterator_range.hpp>

namespace hrv {
namespace {

constexpr double kLatentHeatJPerKg = archenv::LATENT_HEAT_VAPORIZATION; // 水蒸気潜熱の代表値 [J/kg]

 } // namespace

HrvParams readParams(const VertexProperties& node) {
    HrvParams p;
    if (!node.ac_spec.is_object()) return p;
    if (node.ac_spec.contains("eta_t") && node.ac_spec["eta_t"].is_number()) {
        p.eta_t = node.ac_spec["eta_t"].get<double>();
    }
    if (node.ac_spec.contains("eta_x") && node.ac_spec["eta_x"].is_number()) {
        p.eta_x = node.ac_spec["eta_x"].get<double>();
    }
    if (node.ac_spec.contains("recovery") && node.ac_spec["recovery"].is_string()) {
        p.recovery = node.ac_spec["recovery"].get<std::string>();
    } else if (!node.model.empty()) {
        p.recovery = node.model;
    }
    if (node.ac_spec.contains("exhaust_node") && node.ac_spec["exhaust_node"].is_string()) {
        p.exhaust_node = node.ac_spec["exhaust_node"].get<std::string>();
    }
    if (node.ac_spec.contains("ea_node") && node.ac_spec["ea_node"].is_string()) {
        p.exhaust_out = node.ac_spec["ea_node"].get<std::string>();
    } else p.exhaust_out = node.outside_node;
    if (p.recovery != "total") {
        p.eta_x = 0.0;
    }
    p.eta_t = std::clamp(p.eta_t, 0.0, 1.0);
    p.eta_x = std::clamp(p.eta_x, 0.0, 1.0);
    return p;
}

MoistExhaust moistExhaustTemperature(AirState oa, AirState ra, double supplyT,
                                      double exhaustX, const Fraction& te, const Fraction& xe) {
    using namespace thermal_moist_air;
    const double cpv = archenv::SPECIFIC_HEAT_WATER_VAPOR;
    const double lv = archenv::LATENT_HEAT_VAPORIZATION;
    const double dt = ra.t-oa.t, dx = ra.x-oa.x;
    const double cpOA = moistAirCp(oa.x), cpEA = moistAirCp(exhaustX);
    const double hsX = lv + cpv*supplyT;
    const double dh = cpOA*te.value*dt + xe.value*dx*hsX;
    const double he = moistAirEnthalpy(ra.t,ra.x) - dh;
    const double t = (he - lv*exhaustX)/cpEA;
    return {t,
        {cpOA*te.value/cpEA, (xe.value*hsX-cpv*te.value*dt)/cpEA},
        {(moistAirCp(ra.x)-cpOA*te.value)/cpEA, (lv+cpv*ra.t-xe.value*hsX)/cpEA},
        -xe.value*dx*cpv/cpEA, -(lv+cpv*t)/cpEA,
        -(cpOA*dt*te.dOwn+dx*hsX*xe.dOwn)/cpEA,
        -(cpOA*dt*te.dOther+dx*hsX*xe.dOther)/cpEA};
}

DryRecoveryRows dryRecoveryRows(AirState oa, AirState ra,
                                double ms, double me, double etaT, double etaX, bool moistEnthalpy) {
    const auto ts = recoveryBlend(oa.t,ra.t,recoveryFraction(ms,me,etaT));
    const auto xs = recoveryBlend(oa.x,ra.x,recoveryFraction(ms,me,etaX));
    const auto te = recoveryFraction(me,ms,etaT);
    const auto xe = recoveryFraction(me,ms,etaX);
    const auto ex = recoveryBlend(ra.x,oa.x,xe);
    if (!moistEnthalpy) {
        const auto et=recoveryBlend(ra.t,oa.t,te);
        return {
            {{ts.value,xs.value}, {ts.dInlet,0.}, {0.,xs.dInlet},
                {ts.dOther,0.}, {0.,xs.dOther},
                {ts.dOwnMass,xs.dOwnMass}, {ts.dOtherMass,xs.dOtherMass}},
            {{et.value,ex.value}, {et.dOther,0.}, {0.,ex.dOther},
                {et.dInlet,0.}, {0.,ex.dInlet},
                {et.dOtherMass,ex.dOtherMass}, {et.dOwnMass,ex.dOwnMass}}
        };
    }
    const auto et = moistExhaustTemperature(oa,ra,ts.value,ex.value,te,xe);
    return {
        {{ts.value,xs.value}, {ts.dInlet,0.}, {0.,xs.dInlet},
            {ts.dOther,0.}, {0.,xs.dOther},
            {ts.dOwnMass,xs.dOwnMass}, {ts.dOtherMass,xs.dOtherMass}},
        {{et.temperature,ex.value},
            {et.dOutdoor.t+et.dSupplyT*ts.dInlet,0.},
            {et.dOutdoor.x+et.dExhaustX*ex.dOther,ex.dOther},
            {et.dReturn.t+et.dSupplyT*ts.dOther,0.},
            {et.dReturn.x+et.dExhaustX*ex.dInlet,ex.dInlet},
            {et.dOtherMass+et.dSupplyT*ts.dOwnMass+et.dExhaustX*ex.dOtherMass,ex.dOtherMass},
            {et.dOwnMass+et.dSupplyT*ts.dOtherMass+et.dExhaustX*ex.dOwnMass,ex.dOwnMass}}
    };
}

namespace {
// Keep the existing enthalpy reference and operation order used by the
// equilibrium bisection. The same term enters the reduced wet energy row.
double drainEnthalpy(double t) {
    return archenv::LATENT_HEAT_VAPORIZATION +
           archenv::SPECIFIC_HEAT_WATER_VAPOR*t - archenv::vapor_latent_heat(t);
}
double liquidOutletEnthalpy(AirState outlet, double totalX) {
    return thermal_moist_air::moistAirEnthalpy(outlet.t,outlet.x) +
           (totalX-outlet.x)*drainEnthalpy(outlet.t);
}
} // namespace

LiquidEnergyRow liquidEnergyRow(AirState dry, AirState outlet) {
    using namespace thermal_moist_air;
    const double cpv = archenv::SPECIFIC_HEAT_WATER_VAPOR;
    const double hl = drainEnthalpy(outlet.t);
    const double cl = cpv + archenv::LATENT_HEAT_VAPORIZATION_T_COEFF;
    return {liquidOutletEnthalpy(outlet,dry.x)-moistAirEnthalpy(dry.t,dry.x),
            {-moistAirCp(dry.x),hl-(archenv::LATENT_HEAT_VAPORIZATION+cpv*dry.t)},
            {moistAirCp(outlet.x)+(dry.x-outlet.x)*cl,archenv::vapor_latent_heat(outlet.t)}};
}

LiquidEquilibrium equilibrateLiquid(AirState inlet) {
    using namespace thermal_moist_air;
    using aircon::latent::saturationHumidityUpperBound;
    if (aircon::latent::unsaturatedBeforeAndAfterSerialization(inlet.t, inlet.x))
        return {inlet, 0., false};
    // Invalid inputs remain subject to the existing physical state checks.
    if (!std::isfinite(inlet.t) || !std::isfinite(inlet.x) || inlet.x < 0.)
        return {inlet, 0., false};
    const double targetH = moistAirEnthalpy(inlet.t, inlet.x);
    auto vapor = [&](double t) { return std::min(inlet.x, saturationHumidityUpperBound(t)); };
    auto total = [&](double t) {
        const double x = vapor(t);
        return liquidOutletEnthalpy({t,x},inlet.x);
    };
    // Only liquid equilibrium above freezing is supported. Frozen/ice
    // condensation is explicitly left unchanged; no latent heat is invented.
    double lo = std::max(0., inlet.t);
    if (total(lo) > targetH) return {inlet, 0., true};
    double hi = std::max(1., lo+1.);
    while (hi < 80. && total(hi) < targetH) hi = std::min(80., hi+5.);
    if (total(hi) < targetH || !std::isfinite(total(hi))) return {inlet, 0., false};
    // The equilibrium energy is monotone on the liquid-water domain.
    for (int i=0; i<64; ++i) {
        const double t = lo + 0.5*(hi-lo);
        if (total(t) < targetH) lo = t;
        else hi = t;
    }
    const double t = lo + 0.5*(hi-lo);
    const double x = vapor(t);
    return {{t,x}, inlet.x-x, false};
}

MoistRecoveryEquilibrium equilibrateMoistRecovery(AirState outdoor, AirState room,
    AirState drySupply, AirState dryExhaust, const Fraction& te, const Fraction& xe) {
    dryExhaust.t = moistExhaustTemperature(outdoor, room, drySupply.t, dryExhaust.x, te, xe).temperature;
    const auto supply = equilibrateLiquid(drySupply);
    const auto exhaust = equilibrateLiquid(dryExhaust);
    return {supply, exhaust};
}

namespace {
std::vector<std::string> listHrvKeys(const ThermalNetwork& thermalNetwork) {
    std::vector<std::string> keys;
    const auto& g = thermalNetwork.getGraph();
    for (auto v : boost::make_iterator_range(boost::vertices(g))) {
        if (g[v].type == "hrv") keys.push_back(g[v].key);
    }
    std::sort(keys.begin(), keys.end());
    return keys;
}

// Sum parallel connections in their physical direction, including branches
// declared in the opposite orientation. Use exactly the advection mass basis.
double directedMass(const VentilationNetwork& vent, const std::string& from, const std::string& to) {
    const auto& g = vent.getGraph();
    const auto& keys = vent.getKeyToVertex();
    const auto a = keys.find(from), b = keys.find(to);
    if (a == keys.end() || b == keys.end()) return 0.;
    double mass = 0.;
    for (const auto& [src, dst, sign] : {std::tuple<Vertex, Vertex, double>{a->second, b->second, 1.},
                                        {b->second, a->second, -1.}}) {
        for (auto e : boost::make_iterator_range(boost::out_edges(src, g))) {
            const auto& ep = g[e];
            if (boost::target(e,g) == dst && ep.current_enabled)
                mass += sign * archenv::DENSITY_DRY_AIR * ep.flow_rate * ep.advection_density_ratio;
        }
    }
    return mass;
}

struct Boundaries {
    AirState supply, exhaust;
    double ms, me;
    double supplyLiquid = 0., exhaustLiquid = 0.;
    bool unsupportedFrozen = false;
};
AirState state(const VertexProperties& node) { return {node.current_t, node.current_x}; }

Boundaries calculate(const VertexProperties& node, const HrvParams& p,
                     const ThermalNetwork& thermal, const VentilationNetwork& vent,
                     bool moistEnthalpy, bool sensibleLiquidRecovery) {
    const auto& g = thermal.getGraph();
    const auto& keys = thermal.getKeyToVertex();
    auto get = [&](const std::string& key, AirState fallback) {
        const auto it = keys.find(key);
        return it == keys.end() ? fallback : state(g[it->second]);
    };
    const AirState oa = get(node.outside_node, state(node));
    const AirState ra = get(node.in_node, state(node));
    const double ms = directedMass(vent,node.outside_node,node.key);
    const double me = directedMass(vent,node.in_node,p.exhaust_node);
    const auto ts = recoveryFraction(ms,me,p.eta_t);
    const auto xs = recoveryFraction(ms,me,p.eta_x);
    const auto te = recoveryFraction(me,ms,p.eta_t);
    const auto xe = recoveryFraction(me,ms,p.eta_x);
    Boundaries b{{recoveryBlend(oa.t,ra.t,ts).value,recoveryBlend(oa.x,ra.x,xs).value},
                 {recoveryBlend(ra.t,oa.t,te).value,recoveryBlend(ra.x,oa.x,xe).value},ms,me};
    if (ms < 0.) b.supply = get(node.set_node,ra);
    if (me < 0.) b.exhaust = get(p.exhaust_out,oa);
    // In enthalpy mode use the same h(T,x) as air transport. Derive exhaust
    // temperature from the opposing enthalpy transfer and water transfer.
    if ((moistEnthalpy || sensibleLiquidRecovery) && ms > 0. && me > 0.) {
        // In sensible mode keep the specified T/X exchange law. Only
        // the subsequent local liquid equilibrium uses air + drain enthalpy.
        const auto wet = moistEnthalpy
            ? equilibrateMoistRecovery(oa,ra,b.supply,b.exhaust,te,xe)
            : MoistRecoveryEquilibrium{equilibrateLiquid(b.supply),equilibrateLiquid(b.exhaust)};
        b.supply = wet.supply.air;
        b.exhaust = wet.exhaust.air;
        b.supplyLiquid = ms * wet.supply.liquid;
        b.exhaustLiquid = me * wet.exhaust.liquid;
        b.unsupportedFrozen = wet.supply.unsupportedFrozen || wet.exhaust.unsupportedFrozen;
    }
    return b;
}

// A visitor lets both the residual check and boundary update use the same law.
template<class Visit>
void forEachBoundary(const ThermalNetwork& thermal, const VentilationNetwork& vent,
                     bool moistEnthalpy, bool sensibleLiquidRecovery, Visit visit) {
    const auto& g = thermal.getGraph();
    const auto& keys = thermal.getKeyToVertex();
    for (auto v : boost::make_iterator_range(boost::vertices(g))) {
        const auto& node = g[v];
        if (node.type != "hrv" || !keys.count(node.outside_node) || !keys.count(node.in_node)) continue;
        const auto p = readParams(node);
        const auto b = calculate(node,p,thermal,vent,moistEnthalpy,sensibleLiquidRecovery);
        visit(v,b.supply,b);
        const auto ea = keys.find(p.exhaust_node);
        if (ea != keys.end()) visit(ea->second,b.exhaust,b);
    }
}

} // namespace

void updateSupplyBoundaries(ThermalNetwork& thermal,
                                     const VentilationNetwork& vent,
                                     bool moistEnthalpy,
                                     std::ostream& logs, int logVerbosity,
                                     bool updateTemperature, bool updateHumidity, bool sensibleLiquidRecovery) {
    auto& g = thermal.getGraph();
    forEachBoundary(thermal,vent,moistEnthalpy,sensibleLiquidRecovery,[&](Vertex v, AirState next, const Boundaries& b) {
        auto& node = g[v];
        if (updateTemperature) node.current_t = next.t;
        if (updateHumidity) node.current_x = next.x;
        if (logVerbosity >= 2) {
            logs << "　　[HRV] " << node.key << " T=" << node.current_t << " x=" << node.current_x;
            if (node.type == "hrv" && (b.supplyLiquid > 0. || b.exhaustLiquid > 0. || b.unsupportedFrozen))
                logs << " supply_drain_kg_s=" << b.supplyLiquid << " exhaust_drain_kg_s=" << b.exhaustLiquid
                     << " frost_unmodeled=" << b.unsupportedFrozen;
            logs << "\n";
        }
    });
}

BoundaryError boundaryError(const ThermalNetwork& thermal, const VentilationNetwork& vent,
                            bool moistEnthalpy, std::ostream* diagnostics, bool sensibleLiquidRecovery) {
    BoundaryError error;
    const auto& g = thermal.getGraph();
    forEachBoundary(thermal,vent,moistEnthalpy,sensibleLiquidRecovery,[&](Vertex v, AirState next, const Boundaries& b) {
        const double dt = next.t-g[v].current_t;
        const double dx = next.x-g[v].current_x;
        error.temperature = std::max(error.temperature,std::abs(dt));
        error.humidity = std::max(error.humidity,std::abs(dx));
        if (diagnostics)
            *diagnostics << " [node=" << g[v].key << " dT_K=" << dt << " dx_kg_kg=" << dx
                         << " supply_kg_s=" << b.ms << " exhaust_kg_s=" << b.me << "]";
    });
    return error;
}

bool hasRecovery(const ThermalNetwork& thermal) {
    const auto& g = thermal.getGraph();
    for (auto v : boost::make_iterator_range(boost::vertices(g)))
        if (g[v].type == "hrv") return true;
    return false;
}

const std::vector<std::string>& orderedKeys(const ThermalNetwork& thermalNetwork) {
    static thread_local std::vector<std::string> cache;
    cache = listHrvKeys(thermalNetwork);
    return cache;
}

namespace {
std::pair<std::vector<double>, std::vector<double>>
collectRecovered(ThermalNetwork& thermal, const VentilationNetwork& vent) {
    const auto& keys = orderedKeys(thermal);
    std::vector<double> sens(keys.size(),0.), lat(keys.size(),0.);
    const auto& g = thermal.getGraph();
    const auto& keyToV = thermal.getKeyToVertex();
    for (size_t i=0; i<keys.size(); ++i) {
        const auto& node = g[keyToV.at(keys[i])];
        const auto p = readParams(node);
        const auto oa = keyToV.find(node.outside_node);
        if (oa == keyToV.end()) continue;
        const double ms = directedMass(vent,node.outside_node,node.key);
        const double me = directedMass(vent,node.in_node,p.exhaust_node);
        if (!(ms > 0. && me > 0.)) continue;
        sens[i] = ms * archenv::SPECIFIC_HEAT_AIR * (node.current_t-g[oa->second].current_t);
        lat[i] = ms * kLatentHeatJPerKg * (node.current_x-g[oa->second].current_x);
    }
    return {sens,lat};
}
} // namespace

std::vector<double> collectSensibleRecoveredW(ThermalNetwork& thermal, const VentilationNetwork& vent) {
    return collectRecovered(thermal,vent).first;
}
std::vector<double> collectLatentRecoveredW(ThermalNetwork& thermal, const VentilationNetwork& vent) {
    return collectRecovered(thermal,vent).second;
}

} // namespace hrv
