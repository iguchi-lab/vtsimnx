#pragma once

#include "network/ventilation_network.h"
#include "simulation_coupling_control.h"
#include "simulation_metrics.h"
#include "simulation_timestep_state.h"

#include <boost/range/iterator_range.hpp>
#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace simulation::detail {

// Compare adjacent calls within one timestep, including outer aircon restarts.
// The graph topology and branch laws are fixed within this timestep. Capture
// active endpoints before dead-end reduction, and committed outputs afterwards.
struct PressureObservation {
    CouplingProfile& profile;
    double pressureStart, thermalStart;
    std::string input, temperatureBand;
    bool sameSeed = true;
    std::vector<double> previousFlows;
    bool wasRefined = false;

    PressureObservation(CouplingProfile& p, const TimestepSolveMetrics& m, const Graph& g)
        : profile(p), pressureStart(m.pressureMs), thermalStart(m.thermalMs) {
        std::vector<double> temp, fixed, controls, seed;
        for (auto v : boost::make_iterator_range(boost::vertices(g))) {
            seed.push_back(g[v].current_p);
            if (!g[v].calc_p) fixed.push_back(g[v].current_p);
        }
        for (auto e : boost::make_iterator_range(boost::edges(g))) {
            const auto& b = g[e];
            controls.push_back(b.current_enabled ? 1.0 : 0.0);
            if (!b.current_enabled) continue;
            temp.push_back(g[boost::source(e,g)].current_t);
            temp.push_back(g[boost::target(e,g)].current_t);
            controls.insert(controls.end(), {b.current_vol, b.p_max, b.p1, b.q_max, b.q1,
                b.alpha, b.area, b.a, b.n, b.h_from, b.h_to, b.k_total, b.friction_factor,
                b.length, b.diameter, b.zeta_total});
        }
        if (p.seen) {
            sameSeed = seed == p.pressure;
            if (temp != p.temperature) input += "T";
            if (fixed != p.boundary) input += "P";
            if (controls != p.branch) input += "B";
            if (input.empty()) input = "same";
            if (temp.size() == p.temperature.size() && controls == p.branch) {
                double d = 0;
                for (size_t i = 0; i < temp.size(); ++i)
                    d = std::max(d, std::abs(temp[i] - p.temperature[i]));
                temperatureBand = d == 0 ? "equal" : d < 1e-6 ? "lt1e-6" :
                    d < 1e-4 ? "lt1e-4" : d < 1e-2 ? "lt1e-2" : "ge1e-2";
            }
        } else input = "first";
        p.temperature.swap(temp);
        p.boundary.swap(fixed);
        p.branch.swap(controls);
    }

    void finish(const TimestepSolveMetrics& m, const Graph& g, const std::string& cause,
                bool refine, size_t iteration) {
        const CouplingProfile::Totals cost{1, m.pressureMs-pressureStart, m.thermalMs-thermalStart};
        auto add = [&](const std::string& key) { profile.groups[key].add(cost); };
        add("cause/" + cause);
        add("inputs/" + input);
        add("inner/" + std::to_string(std::min<size_t>(iteration, 10)));
        if (refine) add("refined");
        if (!temperatureBand.empty()) add("deltaT/" + temperatureBand);
        std::vector<double> pressures, flows;
        for (auto v : boost::make_iterator_range(boost::vertices(g))) pressures.push_back(g[v].current_p);
        for (auto e : boost::make_iterator_range(boost::edges(g))) {
            flows.push_back(g[e].flow_rate);
            flows.push_back(g[e].advection_density_ratio);
        }
        if (profile.seen) {
            const bool sameP = pressures == profile.pressure;
            const bool sameFlow = flows == profile.transport;
            if (sameP) add("same_pressure");
            if (sameFlow) add("same_transport");
            if (sameP && sameFlow) add("same_outputs");
            if (input == "same" && sameSeed && !refine && sameP && sameFlow)
                add("repeat_candidate");
        }
        profile.pressure.swap(pressures);
        profile.transport.swap(flows);
        if (CouplingProfile::tracing()) previousFlows.swap(flows);
        wasRefined = refine;
        profile.seen = true;
    }
};

// Only compare branch flows from consecutive solves in the same inner loop.
// The signed difference follows the stored edge direction. A flow change is
// an observation, not a stopping criterion.
inline void traceCoupling(PressureObservation& observation, const VentilationNetwork& vent,
                   const CouplingSnapshot& snap, const InnerCouplingEval& eval,
                   int outer, size_t inner, const std::string& cause,
                   const std::string& temperatureKey, double signedTemperature,
                   double alpha, bool refined) {
    auto& profile = observation.profile;
    simulation::CouplingProfile::Peak pressure, flow, atPressure, atTemperature;
    const auto& keys = vent.getPressureKeys();
    const auto values = vent.collectPressureValues();
    for (size_t i = 0; i < std::min({keys.size(), values.size(), snap.pressure.size()}); ++i)
        pressure.consider(keys[i], values[i] - snap.pressure[i]);

    const auto& g = vent.getGraph();
    const auto& prev = observation.previousFlows;
    const bool comparable = inner > 1 && prev.size() == 2 * boost::num_edges(g);
    if (comparable) {
        size_t i = 0;
        for (auto e : boost::make_iterator_range(boost::edges(g))) {
            const auto& a = g[boost::source(e, g)].key;
            const auto& b = g[boost::target(e, g)].key;
            const auto& edge = g[e];
            const double change = edge.flow_rate - prev[i];
            i += 2;
            flow.consider(edge.unique_id, change);
            if (a == pressure.key || b == pressure.key) atPressure.consider(edge.unique_id, change);
            if (a == temperatureKey || b == temperatureKey) atTemperature.consider(edge.unique_id, change);
        }
    }
    profile.record({outer, inner, cause, eval.blockers, refined, alpha,
                    pressure.key, pressure.delta, temperatureKey, signedTemperature,
                    comparable, flow.key, flow.delta, atPressure.key, atPressure.delta,
                    atTemperature.key, atTemperature.delta, eval.delta.pressureChange,
                    eval.delta.temperatureChange, eval.pressureTol, eval.temperatureTol});
}


// One observer per inner loop. The aggregate belongs to the timestep so
// outer restarts share history, but the cause starts afresh on each restart.
class CouplingObserver {
    TimestepSolveMetrics* metrics;
    std::optional<PressureObservation> observation;
    std::string cause;

public:
    CouplingObserver(TimestepSolveMetrics* step, bool pressureCalc,
                     std::string_view outerBoundary = {})
        : metrics(step && pressureCalc && CouplingProfile::enabled() ? step : nullptr) {
        if (!metrics) return;
        if (!metrics->couplingProfile) metrics->couplingProfile.emplace();
        // Observe the actual owner and reason; do not relabel a new outer
        // command as an obsolete inner airflow predictor. A numerical retry
        // is distinct from controls based on a solved demand.
        if (outerBoundary == "flow") cause = "outer_airflow";
        else if (outerBoundary == "ptx_numerical_retry") cause = "outer_numerical_retry";
        else cause = metrics->couplingProfile->seen ? "outer_restart" : "first";
    }

    void begin(const Graph& graph) {
        if (metrics) observation.emplace(*metrics->couplingProfile, *metrics, graph);
    }

    void finish(const Graph& graph, bool refined, size_t iteration) {
        if (observation) observation->finish(*metrics, graph, cause, refined, iteration);
    }

    bool tracing() const { return observation && CouplingProfile::tracing(); }

    void retry(bool airflow) {
        if (metrics) cause = airflow ? "airflow" : "heating_retry";
    }

    void next(bool minimum, unsigned blockers) {
        if (!metrics) return;
        cause = minimum ? "minimum" : "";
        if (blockers & 1u) cause += "P";
        if (blockers & 2u) cause += "T";
        if (blockers & 4u) cause += "X";
        if (blockers & 8u) cause += "Q";
    }

    void trace(const VentilationNetwork& vent, const CouplingSnapshot& snap,
               const InnerCouplingEval& eval, int outer, size_t inner,
               const Graph& thermal, Vertex dominant, double change, double alpha) {
        if (!tracing()) return;
        const std::string key = change == 0 ? std::string{} : thermal[dominant].key;
        traceCoupling(*observation, vent, snap, eval, outer, inner, cause, key,
                      change, alpha, observation->wasRefined);
    }
};

} // namespace simulation::detail
