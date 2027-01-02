#include "core/people.h"
#pragma once

#include "core/coupled_recovery.h"
#include "core/humidity/reduced_coil_water.h"

namespace coupled_solver {
namespace {

using CoolingResponse = std::optional<core::humidity::ReducedFleetWater>;

// The isolated row X=X_n only fixes a reference. With no inflow,
// source or storage its forward outflow equation is m*X=0. Take
// the same one-sided limit in the heat and water transport columns.
double transportHumidity(const MoistHeatRows& heat, const Evaluation& ev, Vertex v, double mass) {
    if (mass==0. && heat.water && heat.water->network.humiditySolverContext().isolated(v)) return 0.;
    return ev.humidityAt(heat.tg,v);
}

void addOccupantColumns(const RecoveryRows& recovery,const Vec& y,Mat& rhs) {
    const auto& rows=recovery.flow;
    const auto& plan=rows.plan;
    const auto& tg=recovery.heat.tg;
    const auto* water=rows.water;
    // d(X generation)/dT, in the same row scaling as the transport system.
    for (const auto& source : people::sources()) {
        if (!source.n) continue;
        const int row = water->transportRow(source.room), temperature = plan.row[source.room];
        if (row < 0 || temperature < 0) continue;
        const int column = rows.np + temperature;
        const double scale = core::humidity::waterRowScale(tg[source.room].effectiveMoistureCapacity(), water->dt);
        rhs(row, column) += people::waterDerivative(source, y[column]) * scale;
    }
}

bool waterResponse(const RecoveryRows& recovery, const Vec& y, const Evaluation& out,
        const CoolingResponse& cooling, Mat& sensitivity, bool densityOnly) {
    const auto& rows = recovery.flow;
    const auto& plan = rows.plan;
    const auto& tg = recovery.heat.tg;
    const auto* water = rows.water;
    auto& ctx=water->network.humiditySolverContext();
    const int n=static_cast<int>(ctx.updateVertices.size());
    const int cols=static_cast<int>(y.size())+(water->densityDependent ? n : 0);
    Mat rhs=Mat::Zero(n,cols);
    Mat massDerivative=Mat::Zero(cooling ? cooling->units.size() : 0,cols);
    if (cooling) for (std::size_t k=0;k<cooling->units.size();++k) {
        const auto& unit=cooling->units[k];
        if (!unit.variableMass) continue;
        const auto terms=coilIntake(rows.vg, tg[unit.inlet].key,tg[unit.unit].key);
        if (std::abs(mass(terms,out)-unit.mass)>massTol) return false;
        rows.addMassColumns(massDerivative,static_cast<int>(k),terms,1.,out);
    }
    for (std::size_t branch=0;branch<out.flows.size();++branch) {
        const auto& f=out.flows[branch];
        const auto [a,b]=plan.ventilationLinks[branch];
        const auto av=plan.thermalIndex[a], bv=plan.thermalIndex[b];
        // Zero mass transport has a zero residual, not necessarily a
        // zero derivative. At exactly zero choose the forward one-sided
        // derivative, consistent with the upwind density in branchFlow.
        if (!f.hasDerivative()) continue;
        const double up=transportHumidity(recovery.heat,out,f.mass>=0. ? av : bv,f.mass);
        auto add=[&](Vertex v,double sign) {
            const int r=water->transportRow(v);
            if (r<0) return;
            // For a mixer the outgoing column cancels identically.
            const double transported=water->mixing[v] ? up-out.humidity[v] : up;
            const double factor=-sign*core::humidity::waterRowScale(tg[v].effectiveMoistureCapacity(),water->dt)*transported;
            rows.addFlowColumns(rhs,r,branch,factor,out);
        };
        add(av,1.);
        add(bv,-1.);
    }
    addOccupantColumns(recovery,y,rhs);
    if (!recovery.addRecoveryHumiditySensitivity(y,out,rhs)) return false;
    const double tol=core::humidity::linearTolerance(water->tolerance);
    // P and T are held fixed during the density iteration. Only F_X
    // contributes to the correction. The final solve checks all columns.
    if (densityOnly) {
        rhs=rhs.rightCols(n).eval();
        if (cooling) massDerivative=massDerivative.rightCols(n).eval();
    }
    return ctx.solveSensitivity(rhs,sensitivity,tol) &&
           (!cooling || core::humidity::applyReducedFleetSensitivity(*cooling,ctx,sensitivity,&massDerivative,densityOnly));
}

} // namespace
} // namespace coupled_solver
