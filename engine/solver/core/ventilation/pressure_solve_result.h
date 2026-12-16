#pragma once

#include "../../vtsim_solver.h"
#include "core/ventilation/pressure_balance.h"

#include <string>
#include <tuple>
#include <utility>

// 圧力ソルバの詳細戻り値。公開の 3 変数 structured binding は solvePressures() 側で互換維持。
struct PressureSolveResult {
    PressureMap pressures;
    FlowRateMap flows;
    ventilation::BranchFlowRateMap branchFlows;
    FlowBalanceMap balances;
    bool accepted = false;
    ventilation::BalanceMetrics metrics{};
    // "primary" / "fallback_warmstart" / "mixed_opening" / "fixed_pressure" / ""（未収束など）
    std::string method;
    // 計測用（Ceres の成功ステップ合計、フォールバック経路を使ったか）
    int ceresIterations = 0;
    bool usedFallback = false;
    // 自前 Newton を試したか・それで受理したか・その反復回数
    bool newtonAttempted = false;
    bool newtonAccepted = false;
    int newtonIterations = 0;
    bool predictionTried = false, predictionUsed = false, predictionRetry = false;
    int predictionDiscarded = 0;

    using TupleType = std::tuple<PressureMap, FlowRateMap, FlowBalanceMap>;

    TupleType asTuple() const& {
        return TupleType{pressures, flows, balances};
    }

    TupleType asTuple() && {
        return TupleType{
            std::move(pressures),
            std::move(flows),
            std::move(balances)};
    }
};

inline PressureSolveResult makePressureSolveResult(
        PressureMap pressures,
        FlowRateMap flows,
        FlowBalanceMap balances,
        bool accepted = false,
        ventilation::BalanceMetrics metrics = {},
        std::string method = {},
        int ceresIterations = 0,
        bool usedFallback = false,
        ventilation::BranchFlowRateMap branchFlows = {}) {
    PressureSolveResult r;
    r.pressures = std::move(pressures);
    r.flows = std::move(flows);
    r.branchFlows = std::move(branchFlows);
    r.balances = std::move(balances);
    r.accepted = accepted;
    r.metrics = metrics;
    r.method = std::move(method);
    r.ceresIterations = ceresIterations;
    r.usedFallback = usedFallback;
    return r;
}
