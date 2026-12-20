#include "hrv/hrv_controller.h"

#include "core/thermal/thermal_moist_air.h"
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

Fraction moistExhaustTemperatureFraction(double own, double other,
                                          double etaT, double etaX,
                                          double returnX, double outdoorX) {
    if (!(own > 0. && other > 0.)) return recoveryFraction(own,other,etaT);
    using thermal_moist_air::moistAirCp;
    const auto fe = recoveryFraction(own,other,etaT);
    const auto fs = recoveryFraction(other,own,etaT);
    const auto ge = recoveryFraction(own,other,etaX);
    const double cpOut = moistAirCp(outdoorX);
    const double w = archenv::SPECIFIC_HEAT_WATER_VAPOR*(returnX-outdoorX);
    const double b = w*ge.value, cpExhaust = moistAirCp(returnX)-b;
    // Te = Tr - F*(Tr-To); latent terms cancel by water conservation.
    // F = (cpOut*fe - b*(1-fs)) / cpExhaust.
    const double f = (cpOut*fe.value-b*(1.-fs.value))/cpExhaust;
    const auto derivative = [&](double dfe,double dfs,double dge) {
        const double db = w*dge;
        return (cpOut*dfe - db*(1.-fs.value) + b*dfs + f*db)/cpExhaust;
    };
    return {f, derivative(fe.dOwn,fs.dOther,ge.dOwn),
               derivative(fe.dOther,fs.dOwn,ge.dOther)};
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

struct State { double t, x; };
struct Boundaries {
    State supply, exhaust;
    double ms, me;
};
State state(const VertexProperties& node) { return {node.current_t, node.current_x}; }

Boundaries calculate(const VertexProperties& node, const HrvParams& p,
                     const ThermalNetwork& thermal, const VentilationNetwork& vent,
                     bool moistEnthalpy) {
    const auto& g = thermal.getGraph();
    const auto& keys = thermal.getKeyToVertex();
    auto get = [&](const std::string& key, State fallback) {
        const auto it = keys.find(key);
        return it == keys.end() ? fallback : state(g[it->second]);
    };
    const State oa = get(node.outside_node, state(node));
    const State ra = get(node.in_node, state(node));
    const double ms = directedMass(vent,node.outside_node,node.key);
    const double me = directedMass(vent,node.in_node,p.exhaust_node);
    const double ts = recoveryFraction(ms,me,p.eta_t).value;
    const double xs = recoveryFraction(ms,me,p.eta_x).value;
    const double te = recoveryFraction(me,ms,p.eta_t).value;
    const double xe = recoveryFraction(me,ms,p.eta_x).value;
    Boundaries b{{oa.t+ts*(ra.t-oa.t),oa.x+xs*(ra.x-oa.x)},
                 {ra.t+te*(oa.t-ra.t),ra.x+xe*(oa.x-ra.x)},ms,me};
    if (ms < 0.) b.supply = get(node.set_node,ra);
    if (me < 0.) b.exhaust = get(p.exhaust_out,oa);
    // In enthalpy mode use the same h(T,x) as air transport. Derive exhaust
    // temperature from the opposing enthalpy transfer and water transfer.
    if (moistEnthalpy && ms > 0. && me > 0.) {
        using namespace thermal_moist_air;
        const double dhPerExhaust = moistAirCp(oa.x)*te*(ra.t-oa.t) +
            xe*(ra.x-oa.x)*(archenv::LATENT_HEAT_VAPORIZATION +
                           archenv::SPECIFIC_HEAT_WATER_VAPOR*b.supply.t);
        const double he = moistAirEnthalpy(ra.t,ra.x) - dhPerExhaust;
        b.exhaust.t = (he - archenv::LATENT_HEAT_VAPORIZATION*b.exhaust.x)/moistAirCp(b.exhaust.x);
    }
    return b;
}

// A visitor lets both the residual check and boundary update use the same law.
template<class Visit>
void forEachBoundary(const ThermalNetwork& thermal, const VentilationNetwork& vent,
                     bool moistEnthalpy, Visit visit) {
    const auto& g = thermal.getGraph();
    const auto& keys = thermal.getKeyToVertex();
    for (auto v : boost::make_iterator_range(boost::vertices(g))) {
        const auto& node = g[v];
        if (node.type != "hrv" || !keys.count(node.outside_node) || !keys.count(node.in_node)) continue;
        const auto p = readParams(node);
        const auto b = calculate(node,p,thermal,vent,moistEnthalpy);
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
                                     bool updateTemperature, bool updateHumidity) {
    auto& g = thermal.getGraph();
    forEachBoundary(thermal,vent,moistEnthalpy,[&](Vertex v, State next, const Boundaries&) {
        auto& node = g[v];
        if (updateTemperature) node.current_t = next.t;
        if (updateHumidity) node.current_x = next.x;
        if (logVerbosity >= 2)
            logs << "　　[HRV] " << node.key << " T=" << node.current_t << " x=" << node.current_x << "\n";
    });
}

BoundaryError boundaryError(const ThermalNetwork& thermal, const VentilationNetwork& vent,
                            bool moistEnthalpy, std::ostream* diagnostics) {
    BoundaryError error;
    const auto& g = thermal.getGraph();
    forEachBoundary(thermal,vent,moistEnthalpy,[&](Vertex v, State next, const Boundaries& b) {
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
