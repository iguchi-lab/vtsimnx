#pragma once
#include "types/graph_types.h"
#include "archenv.h"
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

// Each CLI solve initializes its own set of temperature-dependent sources.
// Thermal rows use Q = intercept - slope*T. The latent part closes the total.
namespace people {
constexpr double Lv = 2501100.; // J/kg, matches the schedule conversion
struct Person {
    Vertex room;
    std::vector<double> count;
    std::vector<std::pair<Vertex, double>> weights;
    double total, reference, sensible, gradient;
    double n = 0, gain = 0, slope = 0;

    double linear(double t) const { return sensible + gradient * (reference - t); }
    double target(double t) const { return n * std::clamp(linear(t), 0., total); }
    double sensibleAt(double t) const { return gain - slope * t; }
};

// Construct the whole input before installing it. Only setup, timestep changes
// and clipping retries may change the active source coefficients.
namespace detail {
struct State {
    std::vector<Person> occupants;
    bool enthalpy;
    unsigned signature = 0;
    bool occupied = false;

    void configure(Person& a, double t) {
        const double q = a.linear(t);
        const double slope = q > 0 && q < a.total ? a.n * a.gradient : 0.;
        if (a.slope != slope) ++signature;
        a.slope = slope;
        a.gain = slope ? a.n * a.linear(0) : a.target(t);
    }
};
inline thread_local State state{};
} // namespace detail

inline const std::vector<Person>& sources() { return detail::state.occupants; }
inline unsigned slopeRevision() { return detail::state.signature; }

class RunScope {
    detail::State previous;
public:
    RunScope(std::vector<Person> input, bool wet)
        : previous(std::exchange(detail::state, detail::State{std::move(input), wet})) {
        // Total enthalpy is injected at the air node. Subtract the sensible
        // share there before distributing it between air and surfaces.
        if (wet) {
            for (auto& source : detail::state.occupants)
                for (auto& [v, weight] : source.weights)
                    if (v == source.room) weight -= 1.;
        }
    }
    RunScope(const RunScope&) = delete;
    RunScope& operator=(const RunScope&) = delete;
    ~RunScope() { detail::state = std::move(previous); }
};

inline double water(const Person& a, double t) {
    const double latent = a.n * a.total - a.sensibleAt(t);
    return latent / (detail::state.enthalpy ? archenv::vapor_enthalpy(t) : Lv);
}

inline double waterDerivative(const Person& a, double t) {
    if (!detail::state.enthalpy) return a.slope / Lv;
    return (a.slope - water(a, t) * archenv::SPECIFIC_HEAT_WATER_VAPOR) / archenv::vapor_enthalpy(t);
}

inline void distribute(Graph& graph, const Person& a, double gain) {
    for (auto [v, weight] : a.weights) graph[v].heat_source += weight * gain;
}

class StepScope {
    Graph& graph;

    void apply(double sign) const {
        for (const auto& a : sources()) {
            if (!a.n) continue;
            distribute(graph, a, sign * a.gain);
            if (detail::state.enthalpy) graph[a.room].heat_source += sign * a.n * a.total;
        }
    }
public:
    StepScope(Graph& g, long step) : graph(g) {
        auto& state = detail::state;
        state.occupied = false;
        for (auto& a : state.occupants) {
            a.n = a.count.at(step);
            state.occupied |= a.n > 0;
            state.configure(a, g[a.room].current_t);
        }
        apply(1.);
    }
    StepScope(const StepScope&) = delete;
    StepScope& operator=(const StepScope&) = delete;
    ~StepScope() { apply(-1.); }
};

inline bool consistent(const Graph& g) {
    if (!detail::state.occupied) return true;
    for (const auto& a : sources()) {
        const double t = g[a.room].current_t;
        if (std::abs(a.sensibleAt(t) - a.target(t)) > 1.e-9) return false;
    }
    return true;
}

// Only a change of clipping branch requires temperatures across rollback.
inline std::vector<double> roomTemperatures(const Graph& g) {
    std::vector<double> result;
    result.reserve(sources().size());
    for (const auto& a : sources()) result.push_back(g[a.room].current_t);
    return result;
}

inline void reselect(Graph& g, const std::vector<double>& temperatures) {
    auto& state = detail::state;
    for (size_t i = 0; i < state.occupants.size(); ++i) {
        auto& a = state.occupants[i];
        const double before = a.gain;
        state.configure(a, temperatures[i]);
        distribute(g, a, a.gain - before);
    }
}
}
