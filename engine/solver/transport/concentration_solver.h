#pragma once

#include "types/common_types.h"
#include "network/node_state_view.h"
#include "types/graph_types.h"
#include "vtsimnx_solver_timing.h"

class VentilationNetwork;
class ContaminantNetwork;

namespace transport {

struct ConcentrationSolveStats {
    bool updated = false;
    int activeVertices = 0;
    bool converged = true;
};

// 濃度（c）を 1 タイムステップ分だけ更新する。
// - 有限体積の未知濃度は、区間内で係数一定として連立系を指数で厳密に進める。
//   V<=0 は定常混合の代数式として消去する。つながり方で方式を変えない。
// - HRV内部節点も同時に解き、閉鎖系のΣV*cを保存する。
// - constants.concentrationCalc=false の場合は何もしない。
// - 非有限・負値を含む解は反映せず converged=false。
ConcentrationSolveStats updateConcentrationIfEnabled(const SimulationConstants& constants,
                                                     VentilationNetwork& ventNetwork,
                                                     Graph& nodeGraph,
                                                     ConstNodeStateView nodeState,
                                                     ContaminantNetwork& contaminantNetwork,
                                                     std::ostream& logs,
                                                     TimingList& timings,
                                                     const std::string& meta);

} // namespace transport
