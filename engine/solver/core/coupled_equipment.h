#pragma once
#include "aircon/aircon_airflow.h"
#include "core/ventilation/flow_jacobian.h"
#include <vector>

namespace coupled_solver {

// Read-only topology checks do not depend on Newton or assembly state.
struct EquipmentTopology {
    const Graph& vg;
    const Graph& tg;

    // A massless fixed-flow coil owns no separate storage
    // equation other than the common mixing row. Prove the actual topology
    // rather than inferring it from the equipment name alone.
    bool fixedCirculation(Vertex coil) const {
        const auto& ac = tg[coil];
        double inlet = 0., supply = 0.;
        unsigned inCount = 0, outCount = 0;
        for (auto e : vg.edges()) {
            const auto& a = vg[vg.source(e)].key;
            const auto& b = vg[vg.target(e)].key;
            if (a != ac.key && b != ac.key) continue;
            const auto& branch = vg[e];
            const double flow = branch.current_enabled ? branch.current_vol : 0.;
            if (FlowCalculation::resolveFlowLaw(branch) != FlowCalculation::FlowLaw::FixedVolume ||
                (branch.current_enabled && branch.current_humidity_generation != 0.) ||
                !(flow >= 0.)) return false;
            if (a == ac.in_node && b == ac.key) {
                inlet += flow; ++inCount;
            } else if (a == ac.key && b != ac.key) {
                supply += flow; ++outCount;
            } else return false;
        }
        return inCount == 1 && outCount > 0 && inlet == supply && (!ac.on || inlet > 0.);
    }

    bool sourceFreeCoil(Vertex coil, const std::vector<Edge>& incident) const {
        if (tg[coil].heat_source!=0.) return false;
        for (auto e : incident) {
            if (tg[e].current_enabled && (tg[e].type != "advection" ||
                                          tg[e].moisture_conductance != 0.)) return false;
        }
        return true;
    }

    bool fixedDuctSetting(Vertex coil) const {
        const auto& ac=tg[coil];
        int fans=0, outlets=0;
        for (auto e : vg.edges()) {
            const auto& a=vg[vg.source(e)].key;
            const auto& b=vg[vg.target(e)].key;
            if (a!=ac.key && b!=ac.key) continue;
            const auto& branch=vg[e];
            if (!branch.current_enabled || branch.current_humidity_generation!=0.) return false;
            if (a==ac.in_node && b==ac.key && branch.type=="fan" && branch.subtype=="aircon" &&
                branch.q_max>0. && branch.p_max>0.) ++fans;
            else if (a==ac.key && b!=ac.key && branch.type!="fan") ++outlets;
            else return false;
        }
        return fans==1 && outlets>0;
    }

    bool jointDuctTopology(Vertex coil, const std::vector<Edge>& incident) const {
        const auto& ac=tg[coil];
        return ac.v==0. && ac.moisture_capacity==0. &&
               sourceFreeCoil(coil,incident) && fixedDuctSetting(coil);
    }

    bool moistAirconTopology(Vertex coil, const std::vector<Edge>& incident) const {
        if (!sourceFreeCoil(coil,incident)) return false;
        // Inactive coils have only transport rows, no controlled outlet.
        if (!tg[coil].on) return true;
        return fixedCirculation(coil) ||
               (tg[coil].calc_p && aircon::airflow::isDuctCentralModel(tg[coil]) && fixedDuctSetting(coil));
    }
};

} // namespace coupled_solver
