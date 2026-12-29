#include "core/people.h"
#include "core/thermal/thermal_direct_internal.h"
#include "core/thermal/thermal_edge_physics.h"

namespace ThermalSolverLinearDirect::detail {

void ThermalRhsPlan::record(const Graph& graph, const TopologyCache& topo, Vertex v, double* diagonal) {
    using Kind = Term::Kind;
    for (Edge edge : topo.incidentEdges[v]) {
        thermal_edge_physics::visitEdgeTermsAtNode(
            graph, edge, v, 1.,
            [&](Vertex col, double coeff) {
                if (diagonal && col == v) *diagonal += coeff;
                if (topo.vertexToParameterIndex[col] < 0)
                    terms.push_back({Kind::KnownTemperature, coeff, col});
            },
            [&](double value) { terms.push_back({Kind::MoistConstant, value}); },
            [&](double sign) { terms.push_back({Kind::HeatGeneration, sign, v, edge}); },
            &topo.moist);
    }
}

double ThermalRhsPlan::evaluate(const Graph& graph, std::size_t row, double rhs) const {
    for (auto k = begin[row]; k < begin[row + 1]; ++k) {
        const auto& term = terms[k];
        switch (term.kind) {
        case Term::Kind::KnownTemperature:
            rhs -= term.coeff * graph[term.vertex].current_t;
            break;
        case Term::Kind::HeatGeneration:
            rhs += term.coeff * graph[term.edge].current_heat_generation;
            break;
        case Term::Kind::MoistConstant:
            rhs += term.coeff;
            break;
        }
    }
    return rhs;
}

CoeffSignatureBreakdown computeCoeffSignatureBreakdown(const Graph& graph, const TopologyCache& topo) {
    using thermal_linear_utils::fnv1a64_update;
    using thermal_linear_utils::hashDoubleBits;

    CoeffSignatureBreakdown s{};
    for (auto e : topo.advectionEdges) {
        const auto& ep = graph[e];
        Vertex sv = graph.source(e);
        Vertex tv = graph.target(e);
        s.flowSig = fnv1a64_update(
            s.flowSig,
            (static_cast<std::uint64_t>(static_cast<std::uint32_t>(sv)) << 32) ^
                static_cast<std::uint64_t>(static_cast<std::uint32_t>(tv)));
        double flowRate = ep.flow_rate;
        if (std::abs(flowRate) < archenv::FLOW_RATE_MIN) flowRate = 0.0;
        s.flowSig = hashDoubleBits(s.flowSig, flowRate);
        // 質量収支では同じ Q でも ṁ が変わり得る（体積収支では常に 1）。
        if (ep.advection_density_ratio != 1.0) {
            s.flowSig = hashDoubleBits(s.flowSig, ep.advection_density_ratio);
        }
        s.flowSig = fnv1a64_update(s.flowSig, ep.is_aircon_inflow ? 1u : 0u);
        // 風量不変でも enable 切替で係数が消えるため、署名に含める。
        s.flowSig = fnv1a64_update(s.flowSig, ep.current_enabled ? 1u : 0u);
    }
    for (auto v : topo.coeffRelevantAirconVertices) {
        const auto& nd = graph[v];
        s.airconOnSig = fnv1a64_update(s.airconOnSig, static_cast<std::uint64_t>(static_cast<std::uint32_t>(v)));
        s.airconOnSig = fnv1a64_update(s.airconOnSig, nd.on ? 1u : 0u);
    }
    for (Vertex setVertex : topo.coeffRelevantSetVertices) {
        if (activeSetpointAircon(graph, topo, setVertex) != std::numeric_limits<Vertex>::max()) {
            s.setNodeActiveSig = fnv1a64_update(s.setNodeActiveSig, static_cast<std::uint64_t>(setVertex));
            s.setNodeActiveSig = fnv1a64_update(s.setNodeActiveSig, 1u);
        }
    }
    // enable 切替は係数パターンを変える（特に conductance / heat_generation）。
    // 枝の両端と種別は構築時の固定ハッシュ、毎回は enable を 64 枝ずつのビット列で畳む（#234）。
    s.enableSig = fnv1a64_update(topo.enableSigStatic, static_cast<std::uint64_t>(topo.enableSigEdges.size()));
    {
        std::uint64_t word = 0;
        std::size_t bit = 0;
        for (auto e : topo.enableSigEdges) {
            if (graph[e].current_enabled) word |= (std::uint64_t{1} << bit);
            if (++bit == 64) {
                s.enableSig = fnv1a64_update(s.enableSig, word);
                word = 0;
                bit = 0;
            }
        }
        if (bit != 0) s.enableSig = fnv1a64_update(s.enableSig, word);
    }

    // 湿りエンタルピー: 移流端点・空気 capacity の current_x / x_n を署名に含める
    if (topo.moist.enabled) {
        s.humidityXSig = fnv1a64_update(s.humidityXSig, topo.moist.dedicatedStorage.empty() ? 1u : 2u);
        for (auto e : topo.advectionEdges) {
            const Vertex sv = graph.source(e);
            const Vertex tv = graph.target(e);
            s.humidityXSig = hashDoubleBits(s.humidityXSig, graph[sv].current_x);
            s.humidityXSig = hashDoubleBits(s.humidityXSig, graph[tv].current_x);
            s.humidityXSig = hashDoubleBits(s.humidityXSig, thermal_edge_physics::vapourInjectionRate(graph[e]));
        }
        if (!topo.vapourOnly.empty()) {
            for (Vertex v : topo.vapourOnlyVertices)
                s.humidityXSig = hashDoubleBits(s.humidityXSig, topo.vapourOnly[v].slope);
        }
        for (const auto& [airV, edge] : topo.airCapacityEdges) {
            s.humidityXSig = hashDoubleBits(s.humidityXSig, graph[airV].current_x);
            s.humidityXSig = hashDoubleBits(
                s.humidityXSig, thermal_edge_physics::humidityXnAt(topo.moist, graph, airV));
        }
    }
    if (const auto revision = people::slopeRevision()) s.flowSig = fnv1a64_update(s.flowSig, revision);
    return s;
}

void fillFixedRowAirconVertex(const Graph& graph, TopologyCache& topo) {
    const size_t n = topo.parameterIndexToVertex.size();
    topo.fixedRowAirconVertex.assign(n, std::numeric_limits<Vertex>::max());
    for (Vertex room : topo.coeffRelevantSetVertices)
        topo.fixedRowAirconVertex[topo.vertexToParameterIndex[room]] = activeSetpointAircon(graph, topo, room);
}

void rebuildRhsPrecomputeForCoeffSig(const Graph& graph, TopologyCache& topo, std::uint64_t coeffSig) {
    const size_t n = topo.parameterIndexToVertex.size();
    topo.rhs.reset(n);
    fillFixedRowAirconVertex(graph, topo);
    for (size_t i = 0; i < n; ++i) {
        if (topo.fixedRowAirconVertex[i] == std::numeric_limits<Vertex>::max())
            topo.rhs.record(graph, topo, balanceVertex(graph, topo, topo.parameterIndexToVertex[i]));
        topo.rhs.begin[i + 1] = topo.rhs.terms.size();
    }
    topo.rhsCoeffSig = coeffSig;
}

void buildRhsOnlyAbsoluteFast(const Graph& graph, const TopologyCache& topo, std::vector<double>& bOut) {

    const size_t n = topo.parameterIndexToVertex.size();
    bOut.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const Vertex v_ac = topo.fixedRowAirconVertex[i];
        if (v_ac != std::numeric_limits<Vertex>::max()) {
            bOut[i] = graph[v_ac].current_pre_temp;
            continue;
        }

        const Vertex rowV = topo.parameterIndexToVertex[i];
        const Vertex balance = balanceVertex(graph, topo, rowV);
        bOut[i] += thermal_edge_physics::heatSourceToRhs(graph[balance].heat_source);
        if (!topo.vapourOnly.empty()) bOut[i] -= topo.vapourOnly[balance].previousW;

        bOut[i] = topo.rhs.evaluate(graph, i, bOut[i]);
    }
}

} // namespace ThermalSolverLinearDirect::detail
