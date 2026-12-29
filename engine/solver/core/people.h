#pragma once
#include "types/graph_types.h"
#include "archenv.h"
#include <algorithm>
#include <cmath>
#include <utility>
#include <stdexcept>

// Each CLI solve initializes its own set of temperature-dependent sources.
// Thermal rows use Q = intercept - slope*T. The latent part closes the total.
namespace people {
constexpr double Lv = 2501100.; // J/kg, matches the schedule conversion
struct Person {
    Vertex room;
    std::vector<double> count;
    std::vector<std::pair<Vertex,double>> weights;
    double total, reference, sensible, gradient;
    double n=0, gain=0, slope=0;
    double linear(double t) const { return sensible + gradient*(reference-t); }
    double target(double t) const { return n*std::clamp(linear(t),0.,total); }
    double delta(double t) const { return gain-slope*t; }
};
// All callbacks run on the solving thread. Scope the state to one run,
// including parse failures, nested runs and early returns.
struct State {
    std::vector<Person> occupants;
    unsigned signature = 0;
    bool occupied = false;
    bool enthalpy = false;
};
inline thread_local State state;
class RunScope {
    State previous;
public:
    explicit RunScope(bool wet) : previous(std::exchange(state, State{})) {
        state.enthalpy = wet;
    }
    RunScope(const RunScope&) = delete;
    RunScope& operator=(const RunScope&) = delete;
    ~RunScope() { state = std::move(previous); }
};

// Express the latent share in the same units as an explicit vapour source.
// In enthalpy mode, injection at air temperature carries h_v(T) per kg.
inline double water(const Person& a,double t) {
    return (a.n*a.total-a.delta(t))/(state.enthalpy ? archenv::vapor_enthalpy(t) : Lv);
}
inline double waterDerivative(const Person& a,double t) {
    if(!state.enthalpy) return a.slope/Lv;
    return (a.slope-water(a,t)*archenv::SPECIFIC_HEAT_WATER_VAPOR)/archenv::vapor_enthalpy(t);
}
inline void configure(Person& a,double t) {
    const double q=a.linear(t);
    const double slope=q>0 && q<a.total ? a.n*a.gradient : 0.;
    if(a.slope!=slope) ++state.signature;
    a.slope=slope;
    a.gain=slope ? a.n*a.linear(0) : a.target(t);
}
inline void apply(Graph& g,const Person& a,double sign) {
    for(auto [v,w]:a.weights) g[v].heat_source+=sign*w*a.gain;
    if(state.enthalpy) g[a.room].heat_source+=sign*a.n*a.total;
}
class StepScope {
    Graph& graph;
public:
    StepScope(Graph& g, long step) : graph(g) {
        state.occupied = false;
        for (auto& a : state.occupants) {
            a.n = a.count.at(step);
            state.occupied |= a.n > 0;
            configure(a, g[a.room].current_t);
        }
        for (const auto& a : state.occupants) if (a.n) apply(graph, a, 1.);
    }
    StepScope(const StepScope&) = delete;
    StepScope& operator=(const StepScope&) = delete;
    ~StepScope() {
        for (const auto& a : state.occupants) if (a.n) apply(graph, a, -1.);
    }
};

inline bool consistent(const Graph& g) {
    if (!state.occupied) return true;
    for (const auto& a : state.occupants) {
        const double t = g[a.room].current_t;
        if (std::abs(a.delta(t) - a.target(t)) > 1.e-9) return false;
    }
    return true;
}

// Only a change of clipping branch requires temperatures across rollback.
inline std::vector<double> roomTemperatures(const Graph& g) {
    std::vector<double> result;
    result.reserve(state.occupants.size());
    for (const auto& a : state.occupants) result.push_back(g[a.room].current_t);
    return result;
}

inline void reselect(Graph& g, const std::vector<double>& temperatures) {
    for (size_t i = 0; i < state.occupants.size(); ++i) {
        auto& a = state.occupants[i];
        const double before = a.gain;
        configure(a, temperatures[i]);
        for (auto [v,w] : a.weights) g[v].heat_source += w * (a.gain - before);
    }
}
}
