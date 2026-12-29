#pragma once

#include "core/coupled_balance.h"
#include "core/thermal/thermal_schur.h"

namespace ThermalSolverLinearDirect::detail {
struct CoupledWallCache {
    ThermalSchur schur;
    int rooms = 0;
    std::uint64_t revision = 0;
    std::vector<std::vector<double>> values;
    std::vector<std::vector<int>> columns;
};
}

namespace coupled_solver {
namespace {

// Keep the factor used for reduction alive through reconstruction of this trial.
struct WallReduction {
    Mat conductance;
    Vec load;
    std::shared_ptr<ThermalSolverLinearDirect::detail::CoupledWallCache> cache;

    bool eliminateWalls(ThermalNetwork& net, Assembly& plan, Result& result) {
        auto& full = plan.full;
        const int nt = plan.nt;
        if (plan.wallCount() == 0) {
            conductance = Mat::Zero(nt,nt);
            load = Eigen::Map<const Vec>(full.b.data(),nt);
            for (int i=0; i<nt; ++i)
                for (std::size_t k=0; k<full.A[i].size(); ++k)
                    conductance(i,full.colIndices[i][k]) += full.A[i][k];
            return true;
        }
        auto& saved = net.directTContext().dryWallCache;
        // Check both W and B exactly. Changes to sources and fixed temperatures
        // affect only the RHS, which reduce() reads on every prediction.
        // A verified assembly hit retains W. Occupancy changes only the
        // room columns of B, refreshed by ThermalSchur::reduce.
        if (saved && result.reusedAssembly && plan.wallFactor == saved &&
            saved->revision == net.getTopologyRevision()) {
            result.reusedWallFactor = true;
        } else if (saved && saved->rooms == nt && saved->revision == net.getTopologyRevision() &&
            std::equal(full.A.begin()+nt, full.A.end(), saved->values.begin(), saved->values.end()) &&
            std::equal(full.colIndices.begin()+nt, full.colIndices.end(),
                       saved->columns.begin(), saved->columns.end())) {
            result.reusedWallFactor = true;
        } else {
            auto fresh = std::make_shared<ThermalSolverLinearDirect::detail::CoupledWallCache>();
            if (!fresh->schur.prepare(full, [&](int i) { return i >= nt; })) return false;
            fresh->schur.bindSources(plan.row,1.);
            fresh->rooms = nt;
            fresh->revision = net.getTopologyRevision();
            fresh->values.assign(full.A.begin()+nt,full.A.end());
            fresh->columns.assign(full.colIndices.begin()+nt,full.colIndices.end());
            saved = std::move(fresh);
        }
        cache = saved;
        plan.wallFactor = saved;
        return cache->schur.reduce(full,&conductance,load);
    }

    bool expand(const Vec& y, int np, int nt, std::vector<double>& x) const {
        if (cache) return cache->schur.expand(y.segment(np,nt),x);
        x.assign(y.data()+np, y.data()+np+nt);
        return true;
    }
};

} // namespace
} // namespace coupled_solver
