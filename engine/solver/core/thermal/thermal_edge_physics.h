#pragma once

#include "core/thermal/heat_calculation.h"
#include "core/thermal/thermal_moist_air.h"
#include "../../archenv/include/archenv.h"

#include <limits>
#include <vector>

// 熱枝の有効判定・符号・行列寄与・後処理熱流量を一箇所に集約する。
// build / RHS precompute / postprocess が同じ定義を参照する。

namespace thermal_edge_physics {

using MoistAssembleContext = thermal_moist_air::MoistAssembleContext;

inline double humidityXnAt(const MoistAssembleContext& moist, const Graph& graph, Vertex v) {
    if (moist.humidityXnByVertex != nullptr) {
        const size_t i = static_cast<size_t>(v);
        if (i < moist.humidityXnByVertex->size()) return (*moist.humidityXnByVertex)[i];
    }
    return graph[v].current_x;
}

inline bool isActive(const EdgeProperties& ep) {
    return ep.current_enabled;
}

// 熱収支定義: Σ流入 + heat_source = 0 ⇔ A*T = -heat_source + (枝の温度非依存項)
inline double heatSourceToRhs(double heatSource) {
    return -heatSource;
}

inline bool isDedicatedAirCapacityEdge(const EdgeProperties& ep) {
    return ep.getTypeCode() == EdgeProperties::TypeCode::Conductance && ep.subtype == "air_capacity";
}

inline bool isAirCapacityEdge(const Graph& graph, Edge edge) {
    const auto& ep = graph[edge];
    if (ep.getTypeCode() != EdgeProperties::TypeCode::Conductance) return false;
    return ep.subtype == "air_capacity" ||
           (ep.subtype == "capacity" &&
            (graph[graph.target(edge)].v > 0.0 ||
             graph[graph.source(edge)].v > 0.0));
}

inline Vertex airVertexOfCapacityEdge(const Graph& graph, Edge edge) {
    const Vertex tv = graph.target(edge);
    if (graph[tv].v > 0.0) return tv;
    const Vertex sv = graph.source(edge);
    if (graph[sv].v > 0.0) return sv;
    // air_capacity で v 未設定のときは target を空気とみなす
    return tv;
}

inline Vertex capacityRefVertexOfEdge(const Graph& graph, Edge edge) {
    const Vertex airV = airVertexOfCapacityEdge(graph, edge);
    const Vertex sv = graph.source(edge);
    return (airV == sv) ? graph.target(edge) : sv;
}

inline double airRhoVOverDt(const Graph& graph, Edge edge, const MoistAssembleContext& moist) {
    const Vertex airV = airVertexOfCapacityEdge(graph, edge);
    if (!isDedicatedAirCapacityEdge(graph[edge]) && airV < moist.dedicatedStorage.size() &&
        moist.dedicatedStorage[airV]) return 0.;
    return thermal_moist_air::rhoVOverDtFromVolume(graph[airV].v, moist.dt);
}

// Generation enters the declared target independently of airflow direction.
// Vapour entering or leaving from outside the room carries its own enthalpy;
// room evaporation carries no external heat (liquid enthalpy reference neglected).
inline double vapourInjectionRate(const EdgeProperties& ep) {
    return ep.current_enabled && ep.humidity_source_type != "room_evaporation"
        ? ep.current_humidity_generation : 0.0;
}

// Inlet heat of an operating coil is handled by its equipment constraint.
// Use the same downstream node and exclusion in coefficients, RHS and output.
struct AdvectionDestination {
    Vertex vertex;
    bool receivesHeat;
};

inline AdvectionDestination advectionDestination(const Graph& graph, const EdgeProperties& ep,
                                                 Vertex sv, Vertex tv) {
    if (ep.flow_rate > 0.)
        return {tv, !(ep.is_aircon_inflow && graph[tv].on)};
    return {sv, !(graph[sv].getTypeCode() == VertexProperties::TypeCode::Aircon && graph[sv].on)};
}

// One conductance contributes equal and opposite coefficients. The
// caller chooses the row orientation and order of the two columns.
template<class Add>
inline void addConductionPair(Vertex first, Vertex second, double firstCoeff, Add&& add) {
    add(first, firstCoeff);
    add(second, -firstCoeff);
}

// 温度に比例する係数だけを組み立てる（conductance / advection の a0,b0）。
// 湿りエンタルピーの温度非依存項は assembleMoistConstRhsAtNode 側。
template <typename AddCoeffOrKnown>
inline void assembleTemperatureCoeffsAtNode(const Graph& graph,
                                            Edge edge,
                                            Vertex v,
                                            double f,
                                            AddCoeffOrKnown&& addCoeffOrKnown,
                                            const MoistAssembleContext* moist = nullptr) {
    const auto& ep = graph[edge];
    if (!isActive(ep)) return;

    const Vertex sv = graph.source(edge);
    const Vertex tv = graph.target(edge);
    const auto tc = ep.getTypeCode();
    const bool moistOn = moist != nullptr && moist->enabled;

    if (tc == EdgeProperties::TypeCode::Conductance) {
        if (moistOn && isAirCapacityEdge(graph, edge)) {
            const Vertex airV = airVertexOfCapacityEdge(graph, edge);
            const Vertex capV = capacityRefVertexOfEdge(graph, edge);
            const double xNp1 = graph[airV].current_x;
            const double xN = humidityXnAt(*moist, graph, airV);
            const double cpv = archenv::SPECIFIC_HEAT_WATER_VAPOR;
            const double rhoV_dt = airRhoVOverDt(graph, edge, *moist);

            if (isDedicatedAirCapacityEdge(ep)) {
                // 専用 air_capacity: 全湿り蓄積 ρV/Δt * Δh（conductance は使わない）
                const double cpNp1 = thermal_moist_air::moistAirCp(xNp1);
                const double cpN = thermal_moist_air::moistAirCp(xN);
                if (v == airV) {
                    addCoeffOrKnown(airV, f * (-rhoV_dt * cpNp1));
                    addCoeffOrKnown(capV, f * (+rhoV_dt * cpN));
                }
                return;
            }

            // レガシー capacity + v>0: 乾き conductance を維持し、水蒸気分だけ加算
            const double k = ep.conductance;
            if (v == airV) {
                addCoeffOrKnown(airV, f * (-k));
                addCoeffOrKnown(capV, f * (+k));
                addCoeffOrKnown(airV, f * (-rhoV_dt * xNp1 * cpv));
                addCoeffOrKnown(capV, f * (+rhoV_dt * xN * cpv));
            }
            return;
        }
        addConductionPair(sv, tv, f * (sv == v ? -ep.conductance : ep.conductance), addCoeffOrKnown);
        return;
    }

    if (tc == EdgeProperties::TypeCode::Advection) {
        if (moistOn && v == tv)
            addCoeffOrKnown(tv, f * vapourInjectionRate(ep) * archenv::SPECIFIC_HEAT_WATER_VAPOR);
        double flowRate = ep.flow_rate;
        if (std::abs(flowRate) < archenv::FLOW_RATE_MIN) return;

        const auto destination = advectionDestination(graph, ep, sv, tv);
        if (!destination.receivesHeat || destination.vertex != v) return;
        double mCpS, mCpT;
        if (moistOn) {
            const double mDot = thermal_moist_air::massFlowKgPerS(flowRate) * ep.advection_density_ratio;
            mCpS = mDot * thermal_moist_air::moistAirCp(graph[sv].current_x);
            mCpT = mDot * thermal_moist_air::moistAirCp(graph[tv].current_x);
        } else {
            mCpS = mCpT = archenv::DENSITY_DRY_AIR * archenv::SPECIFIC_HEAT_AIR * flowRate *
                          ep.advection_density_ratio;
        }
        // Keep coefficient insertion order for forward and reverse flow.
        if (flowRate > 0.) {
            addCoeffOrKnown(sv, f * (+mCpS));
            addCoeffOrKnown(tv, f * (-mCpT));
        } else {
            addCoeffOrKnown(tv, f * (-mCpT));
            addCoeffOrKnown(sv, f * (+mCpS));
        }
        return;
    }
}

// 湿りエンタルピーの温度非依存 RHS（潜熱差分など）。A*T = b の b へ加算。
template <typename AddRhs>
inline void assembleMoistConstRhsAtNode(const Graph& graph,
                                        Edge edge,
                                        Vertex v,
                                        double f,
                                        AddRhs&& addRhs,
                                        const MoistAssembleContext& moist) {
    if (!moist.enabled || !isActive(graph[edge])) return;

    const auto& ep = graph[edge];
    const Vertex sv = graph.source(edge);
    const Vertex tv = graph.target(edge);
    const auto tc = ep.getTypeCode();
    const double Lv = archenv::LATENT_HEAT_VAPORIZATION;

    if (tc == EdgeProperties::TypeCode::Advection) {
        if (v == tv) addRhs(-f * vapourInjectionRate(ep) * Lv);
        double flowRate = ep.flow_rate;
        if (std::abs(flowRate) < archenv::FLOW_RATE_MIN) return;
        const double mDot = thermal_moist_air::massFlowKgPerS(flowRate) * ep.advection_density_ratio;
        const double xs = graph[sv].current_x;
        const double xt = graph[tv].current_x;
        // 流入 = mDot*(h_s-h_t) → A*T = -hs - mDot*Lv*(xs-xt) のため b へ -潜熱項
        const double latentW = mDot * Lv * (xs - xt);
        const auto destination = advectionDestination(graph, ep, sv, tv);
        if (destination.receivesHeat && destination.vertex == v) addRhs(f * (-latentW));
        return;
    }

    if (tc == EdgeProperties::TypeCode::Conductance && isAirCapacityEdge(graph, edge)) {
        const Vertex airV = airVertexOfCapacityEdge(graph, edge);
        if (v != airV) return;
        const double rhoV_dt = airRhoVOverDt(graph, edge, moist);
        const double xNp1 = graph[airV].current_x;
        const double xN = humidityXnAt(moist, graph, airV);
        // 水蒸気潜熱差分（専用・レガシー共通）: b += (ρV/Δt)*Lv*(x_np1 - x_n)
        addRhs(f * (rhoV_dt * Lv * (xNp1 - xN)));
    }
}

// heat_generation の RHS 符号（A*T = b 側）。sv 側 +q、tv 側 -q。
inline double heatGenerationRhsSignAtNode(Vertex v, Vertex sv) {
    return (sv == v) ? +1.0 : -1.0;
}

// Separate the sign of a scheduled gain from its current value. A zero
// gain today must remain in a cached row for the next time step.
template <typename AddCoeff, typename AddConstant, typename AddGain>
inline void visitEdgeTermsAtNode(const Graph& graph, Edge edge, Vertex v, double f,
                                 AddCoeff&& addCoeff, AddConstant&& addConstant, AddGain&& addGain,
                                 const MoistAssembleContext* moist) {
    const auto& ep = graph[edge];
    if (!isActive(ep)) return;
    assembleTemperatureCoeffsAtNode(graph, edge, v, f, addCoeff, moist);
    if (moist && moist->enabled)
        assembleMoistConstRhsAtNode(graph, edge, v, f, addConstant, *moist);
    if (ep.getTypeCode() == EdgeProperties::TypeCode::HeatGeneration)
        addGain(f * heatGenerationRhsSignAtNode(v, graph.source(edge)));
}

// フル行列構築向け: 温度係数 + 可変 RHS（発熱・湿り定数項）を同時に適用。
template <typename AddCoeffOrKnown, typename AddRhs>
inline void assembleEdgeAtNode(const Graph& graph,
                               Edge edge,
                               Vertex v,
                               double f,
                               AddCoeffOrKnown&& addCoeffOrKnown,
                               AddRhs&& addRhs,
                               const MoistAssembleContext* moist = nullptr) {
    visitEdgeTermsAtNode(graph, edge, v, f, addCoeffOrKnown, addRhs, [&](double sign) {
        const double q = graph[edge].current_heat_generation;
        if (q != 0.0) addRhs(sign * q);
    }, moist);
}

// 1 本の edge の後処理評価結果。熱収支への寄与（src/tgt）と、出力用の熱流内訳を持つ。
// 内訳（heatRate）を edge へ書き込むかどうかは呼び出し側が決める。
struct EdgePostprocessEval {
    bool active = false;
    double heatRate = 0.0;
    double addSrc = 0.0; // heatBalance[source] へ加算する値
    double addTgt = 0.0; // heatBalance[target] へ加算する値
};

// 後処理の物理評価（graph は変更しない）。accumulatePostprocess と同一の式。
inline EdgePostprocessEval evaluatePostprocess(const Graph& graph,
                                               Edge e,
                                               const MoistAssembleContext* moist = nullptr) {
    EdgePostprocessEval r;
    const auto& ep = graph[e];
    const Vertex sv = graph.source(e);
    const Vertex tv = graph.target(e);

    if (!isActive(ep)) return r;
    r.active = true;

    const double Ts = graph[sv].current_t;
    const double Tt = graph[tv].current_t;
    const auto tc = ep.getTypeCode();
    const bool moistOn = moist != nullptr && moist->enabled;

    if (tc == EdgeProperties::TypeCode::Advection) {
        double Q = moistOn ? HeatCalculation::calcAdvectionHeatMoist(
                                 Ts, graph[sv].current_x, Tt, graph[tv].current_x, ep)
                           : HeatCalculation::calcAdvectionHeat(Ts, Tt, ep);
        const auto destination = advectionDestination(graph, ep, sv, tv);
        if (!destination.receivesHeat) Q = 0.0;
        // Match the original convention even for a self-loop.
        if (ep.flow_rate > 0.) r.addTgt = Q;
        else r.addSrc = Q;
        r.heatRate = Q;  // Advection only; injection is a separate target-node source.
        if (moistOn)
            r.addTgt += vapourInjectionRate(ep) *
                archenv::vapor_enthalpy(Tt);
        return r;
    }

    if (moistOn && isAirCapacityEdge(graph, e)) {
        const Vertex airV = airVertexOfCapacityEdge(graph, e);
        const Vertex capV = capacityRefVertexOfEdge(graph, e);
        const double Tn = graph[capV].current_t;
        const double Tnp1 = graph[airV].current_t;
        const double xNp1 = graph[airV].current_x;
        const double xN = humidityXnAt(*moist, graph, airV);
        const double rhoV_dt = airRhoVOverDt(graph, e, *moist);
        const double cpv = archenv::SPECIFIC_HEAT_WATER_VAPOR;
        const double Lv = archenv::LATENT_HEAT_VAPORIZATION;
        double Q = 0.0;
        if (isDedicatedAirCapacityEdge(ep)) {
            const double hN = thermal_moist_air::moistAirEnthalpy(Tn, xN);
            const double hNp1 = thermal_moist_air::moistAirEnthalpy(Tnp1, xNp1);
            Q = rhoV_dt * (hN - hNp1);
        } else {
            // 乾き conductance + 水蒸気分
            Q = ep.conductance * (Tn - Tnp1) +
                rhoV_dt * (xN * cpv * Tn - xNp1 * cpv * Tnp1 + Lv * (xN - xNp1));
        }
        r.heatRate = Q;
        r.addSrc = -Q;
        r.addTgt = Q;
        return r;
    }

    const double Q = HeatCalculation::calculateUnifiedHeat(Ts, Tt, ep, tc);
    r.heatRate = Q;
    r.addSrc = -Q;
    r.addTgt = Q;
    return r;
}

// 熱流の内訳（heat_rate）を edge へ書き込む。非活性 edge は 0 にする。
inline void storePostprocessBreakdown(Edge, EdgeProperties& ep, const EdgePostprocessEval& r) {
    ep.heat_rate = r.active ? r.heatRate : 0.0;
}

// 熱収支だけを加算する（受理判定・連成反復用）。edge の出力用内訳は書き換えない。
// 内訳は採用状態で accumulatePostprocess を一度走らせて確定する。
inline void accumulateBalanceOnly(const Graph& graph,
                                  Edge e,
                                  std::vector<double>& heatBalance,
                                  const MoistAssembleContext* moist = nullptr) {
    const EdgePostprocessEval r = evaluatePostprocess(graph, e, moist);
    if (!r.active) return;
    heatBalance[static_cast<size_t>(graph.source(e))] += r.addSrc;
    heatBalance[static_cast<size_t>(graph.target(e))] += r.addTgt;
}

// 後処理: heat_rate を更新し、熱収支ベクトルへ流入寄与を加算する。
inline void accumulatePostprocess(Graph& graph,
                                  Edge e,
                                  std::vector<double>& heatBalance,
                                  const MoistAssembleContext* moist = nullptr) {
    const EdgePostprocessEval r = evaluatePostprocess(graph, e, moist);
    storePostprocessBreakdown(e, graph[e], r);
    if (!r.active) return;
    heatBalance[static_cast<size_t>(graph.source(e))] += r.addSrc;
    heatBalance[static_cast<size_t>(graph.target(e))] += r.addTgt;
}

} // namespace thermal_edge_physics
