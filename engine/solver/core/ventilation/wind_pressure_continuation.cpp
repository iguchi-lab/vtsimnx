#include "core/ventilation/wind_pressure_continuation.h"

#include "core/ventilation/flow_calculation.h"
#include "core/ventilation/pressure_solver.h"
#include "network/ventilation_network.h"
#include "utils/utils.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <utility>

#include <boost/range/iterator_range.hpp>

namespace ventilation {
namespace {

std::map<std::string, double> snapshotPressures(const Graph& graph) {
    std::map<std::string, double> out;
    for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
        out.emplace(graph[v].key, graph[v].current_p);
    }
    return out;
}

void restorePressures(Graph& graph,
                      const std::unordered_map<std::string, Vertex>& keyToVertex,
                      const std::map<std::string, double>& snapshot) {
    for (const auto& entry : snapshot) {
        const auto it = keyToVertex.find(entry.first);
        if (it != keyToVertex.end()) {
            graph[it->second].current_p = entry.second;
        }
    }
}

void applyUnknownPressures(Graph& graph,
                           const std::unordered_map<std::string, Vertex>& keyToVertex,
                           const PressureMap& pressures) {
    for (const auto& entry : pressures) {
        const auto it = keyToVertex.find(entry.first);
        if (it == keyToVertex.end()) continue;
        auto& node = graph[it->second];
        if (node.calc_p) {
            node.current_p = entry.second;
        }
    }
}

void setInterpolatedWind(Graph& graph,
                         const std::unordered_map<std::string, Vertex>& keyToVertex,
                         const std::map<std::string, double>& start,
                         const std::map<std::string, double>& target,
                         int step,
                         int divisions) {
    const bool atTarget = (step == divisions);
    const double fraction = static_cast<double>(step) / static_cast<double>(divisions);
    for (const auto& entry : target) {
        const auto it = keyToVertex.find(entry.first);
        if (it == keyToVertex.end()) continue;
        if (atTarget) {
            graph[it->second].current_p = entry.second;
            continue;
        }
        const auto startIt = start.find(entry.first);
        const double origin = (startIt == start.end()) ? entry.second : startIt->second;
        graph[it->second].current_p = origin + fraction * (entry.second - origin);
    }
}

std::string formatWindMap(const std::map<std::string, double>& wind) {
    std::ostringstream oss;
    oss << std::scientific << std::setprecision(6);
    bool first = true;
    for (const auto& entry : wind) {
        if (!first) oss << ',';
        first = false;
        oss << entry.first << '=' << entry.second;
    }
    return oss.str();
}

void recordSolveMetrics(simulation::TimestepSolveMetrics* metrics,
                        const PressureSolveResult& result) {
    if (metrics == nullptr) return;
    ++metrics->pressureSolveCalls;
    metrics->pressureCeresIterations +=
        static_cast<std::size_t>(std::max(0, result.ceresIterations));
    if (result.usedFallback) ++metrics->pressureFallbackCount;
}

const FlowBalanceMap::value_type* worstUnknownResidual(
        const Graph& graph, const std::unordered_map<std::string, Vertex>& keyToVertex,
        const PressureSolveResult& result) {
    const FlowBalanceMap::value_type* worst = nullptr;
    for (const auto& entry : result.balances) {
        const auto it = keyToVertex.find(entry.first);
        if (it == keyToVertex.end() || !graph[it->second].calc_p ||
            !std::isfinite(entry.second)) continue;
        if (!worst || std::abs(entry.second) > std::abs(worst->second)) worst = &entry;
    }
    return worst;
}

void logWorstUnknownResidual(const Graph& graph,
                             const std::unordered_map<std::string, Vertex>& keyToVertex,
                             const PressureSolveResult& result,
                             std::ostream& logs) {
    const auto* residual = worstUnknownResidual(graph, keyToVertex, result);
    if (!residual || residual->second == 0.0) return;
    const auto& [worst, signedResidual] = *residual;
    {
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(6);
        oss << "[INFO] 風圧継続診断: 残差最大の未知圧ノード=" << worst
            << " signed_residual_m3_s=" << signedResidual;
        writeDomainLog(logs, "圧力", oss.str());
    }

    const Vertex vertex = keyToVertex.at(worst);
    auto totalPressure = [&](Vertex v, double height) {
        const auto& node = graph[v];
        const auto pIt = result.pressures.find(node.key);
        const double p = (pIt == result.pressures.end()) ? node.current_p : pIt->second;
        return p - calculateDensity(node.current_t) * archenv::GRAVITY * height;
    };
    for (auto e : boost::make_iterator_range(boost::edges(graph))) {
        const Vertex a = boost::source(e, graph);
        const Vertex b = boost::target(e, graph);
        if (a != vertex && b != vertex) continue;
        const auto& branch = graph[e];
        const double dp = totalPressure(a, branch.h_from) - totalPressure(b, branch.h_to);
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(6);
        oss << "[INFO] 風圧継続診断: branch=" << branch.unique_id
            << " from=" << graph[a].key << " to=" << graph[b].key
            << " type=" << branch.type
            << " enabled=" << (branch.current_enabled ? 1 : 0)
            << " dp_pa=" << dp
            << " q_m3_s=" << FlowCalculation::calculateUnifiedFlow(dp, branch);
        writeDomainLog(logs, "圧力", oss.str());
    }
}

} // namespace

nlohmann::json describePressureCandidate(
        const Graph& graph,
        const std::unordered_map<std::string, Vertex>& keyToVertex,
        const PressureSolveResult& result,
        const char* kind) {
    nlohmann::json event{{"kind", kind}, {"accepted", result.accepted},
                        {"method", result.method}, {"worst_residual", nullptr}};
    if (const auto* residual = worstUnknownResidual(graph, keyToVertex, result)) {
        event["worst_residual"] = {{"node", residual->first},
                                  {"signed_m3_s", residual->second}};
    }
    return event;
}

void WindPressureHistory::clear() {
    accepted_.clear();
    start_.clear();
    target_.clear();
    eligible_ = false;
}

bool WindPressureHistory::prepare(const Graph& graph,
                                  const std::unordered_map<std::string, Vertex>& keyToVertex,
                                  const std::vector<std::string>& windKeys) {
    eligible_ = false;
    start_.clear();
    target_.clear();
    for (const auto& key : windKeys) {
        const auto it = keyToVertex.find(key);
        if (it == keyToVertex.end()) continue;
        target_.emplace(key, graph[it->second].current_p);
    }
    if (target_.empty() || accepted_.empty()) {
        return false;
    }
    if (accepted_.size() != target_.size()) {
        accepted_.clear();
        return false;
    }
    for (const auto& entry : target_) {
        if (accepted_.find(entry.first) == accepted_.end()) {
            accepted_.clear();
            return false;
        }
    }
    if (accepted_ == target_) {
        return false;
    }
    start_ = accepted_;
    eligible_ = true;
    return true;
}

void WindPressureHistory::commitAcceptedTarget() {
    accepted_ = target_;
}

std::vector<std::string> identifyWindPressureNodes(
        const Graph& graph,
        const std::optional<std::vector<std::string>>& configured,
        std::ostream& logs) {
    std::vector<std::string> keys;
    if (configured.has_value()) {
        for (const auto& key : *configured) {
            bool found = false;
            for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
                if (graph[v].key != key) continue;
                found = true;
                if (!graph[v].calc_p) {
                    keys.push_back(key);
                } else {
                    writeDomainLog(logs, "圧力",
                                   "[WARN] wind_pressure_nodes の '" + key +
                                       "' は calc_p=true のため風圧継続の対象外です");
                }
                break;
            }
            if (!found) {
                writeDomainLog(logs, "圧力",
                               "[WARN] wind_pressure_nodes の '" + key +
                                   "' が換気回路網にありません");
            }
        }
        return keys;
    }
    for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
        if (!graph[v].calc_p) {
            keys.push_back(graph[v].key);
        }
    }
    std::sort(keys.begin(), keys.end());
    return keys;
}

namespace {

// Trial pressures must not survive a rejected solve or an exception.
class PressureTrials {
public:
    PressureTrials(Graph& graph, const std::unordered_map<std::string, Vertex>& keys)
        : graph_(graph), keys_(keys), snapshot_(snapshotPressures(graph)) {}

    PressureTrials(const PressureTrials&) = delete;
    PressureTrials& operator=(const PressureTrials&) = delete;

    ~PressureTrials() {
        if (!accepted_) reset();
    }

    void reset() { restorePressures(graph_, keys_, snapshot_); }
    void accept() noexcept { accepted_ = true; }
    const PressureMap& snapshot() const { return snapshot_; }

private:
    Graph& graph_;
    const std::unordered_map<std::string, Vertex>& keys_;
    PressureMap snapshot_;
    bool accepted_ = false;
};

std::optional<PressureSolveResult> retryAtFixedWind(
        Graph& graph,
        const std::unordered_map<std::string, Vertex>& keyToVertex,
        PressureTrials& trials,
        const PressureSolveResult& first,
        std::ostream& logs,
        bool refinePressure,
        const PressureSolveFn& solve,
        simulation::TimestepSolveMetrics* metrics) {
    PressureMap candidate;
    PressureMap midpoint;
    for (const auto& [key, pressure] : first.pressures) {
        const auto vertex = keyToVertex.find(key);
        const auto previous = trials.snapshot().find(key);
        if (vertex == keyToVertex.end() || !graph[vertex->second].calc_p ||
            previous == trials.snapshot().end() || !std::isfinite(pressure)) continue;
        candidate.emplace(key, pressure);
        midpoint.emplace(key, 0.5 * (previous->second + pressure));
    }
    struct Attempt { const char* name; const PressureMap* seed; bool refine; };
    const Attempt attempts[] = {
        {"candidate", &candidate, true},
        {"midpoint", &midpoint, true},
        {"original", nullptr, !refinePressure},
    };
    for (const auto& attempt : attempts) {
        if (attempt.seed && attempt.seed->empty()) continue;
        trials.reset();
        if (attempt.seed) applyUnknownPressures(graph, keyToVertex, *attempt.seed);
        auto retry = solve(attempt.refine);
        recordSolveMetrics(metrics, retry);
        if (metrics) {
            auto event = describePressureCandidate(graph, keyToVertex, retry, "fixed_wind_retry");
            event["seed"] = attempt.name;
            event["refine"] = attempt.refine;
            metrics->pressureDiagnostics.record(std::move(event));
        }
        std::ostringstream oss;
        oss << std::scientific << "[FixedWindRetry] seed=" << attempt.name
            << " refine=" << attempt.refine << " accepted=" << retry.accepted
            << " residual_m3_s=" << retry.metrics.maxAbs << " method=" << retry.method;
        writeDomainLog(logs, "圧力", oss.str());
        if (retry.accepted) return retry;
    }
    return std::nullopt;
}

std::optional<PressureSolveResult> retryAcrossWindChange(
        Graph& graph,
        const std::unordered_map<std::string, Vertex>& keyToVertex,
        PressureTrials& trials,
        const WindPressureHistory& history,
        std::ostream& logs,
        bool refinePressure,
        const PressureSolveFn& solve,
        simulation::TimestepSolveMetrics* metrics) {
    if (metrics != nullptr) {
        ++metrics->pressureWindContinuationAttempts;
    }
    {
        std::ostringstream oss;
        oss << "[INFO] 風圧継続: 開始 start={" << formatWindMap(history.start())
            << "} target={" << formatWindMap(history.target()) << "}";
        writeDomainLog(logs, "圧力", oss.str());
    }

    for (int divisions : kWindContinuationDivisions) {
        trials.reset();
        for (int i = 0; i <= divisions; ++i) {
            setInterpolatedWind(graph, keyToVertex, history.start(), history.target(),
                                i, divisions);
            const bool refine = refinePressure && (i == divisions);
            auto next = solve(refine);
            recordSolveMetrics(metrics, next);
            if (metrics) {
                auto event = describePressureCandidate(graph, keyToVertex, next, "wind_continuation");
                event["divisions"] = divisions;
                event["segment"] = i;
                // Intermediate successes are seeds, not accepted timestep solutions.
                event["at_target"] = i == divisions;
                metrics->pressureDiagnostics.record(std::move(event));
            }
            {
                std::ostringstream oss;
                oss << std::scientific << std::setprecision(6);
                oss << "[INFO] 風圧継続: N=" << divisions << " i=" << i << "/" << divisions
                    << " accepted=" << (next.accepted ? 1 : 0)
                    << " method=" << (next.method.empty() ? "none" : next.method)
                    << " residual_m3_s=" << next.metrics.maxAbs
                    << " refine=" << (refine ? 1 : 0);
                writeDomainLog(logs, "圧力", oss.str());
            }
            if (!next.accepted) {
                break;
            }
            if (i == divisions) {
                if (metrics != nullptr) {
                    ++metrics->pressureWindContinuationAccepted;
                }
                return next;
            }
            applyUnknownPressures(graph, keyToVertex, next.pressures);
        }
    }

    return std::nullopt;
}

} // namespace

PressureSolveResult runWindPressureContinuation(
        Graph& graph,
        const std::unordered_map<std::string, Vertex>& keyToVertex,
        WindPressureHistory& history,
        std::ostream& logs,
        bool refinePressure,
        const PressureSolveFn& solve,
        simulation::TimestepSolveMetrics* metrics) {
    PressureTrials trials(graph, keyToVertex);
    auto first = solve(refinePressure);
    recordSolveMetrics(metrics, first);
    if (first.accepted) {
        if (metrics && first.usedFallback) {
            metrics->pressureDiagnostics.record(
                describePressureCandidate(graph, keyToVertex, first,
                    first.method == "mixed_opening" ? "mixed_opening_fallback" : "supernode_fallback"));
        }
        history.commitAcceptedTarget();
        trials.accept();
        return first;
    }

    logWorstUnknownResidual(graph, keyToVertex, first, logs);
    if (metrics) {
        metrics->pressureDiagnostics.record(
            describePressureCandidate(graph, keyToVertex, first, "initial_rejection"));
    }
    std::optional<PressureSolveResult> retry;
    if (history.eligible()) {
        retry = retryAcrossWindChange(graph, keyToVertex, trials, history, logs,
                                      refinePressure, solve, metrics);
    } else if (!history.target().empty() && history.accepted() == history.target()) {
        retry = retryAtFixedWind(graph, keyToVertex, trials, first, logs,
                                refinePressure, solve, metrics);
    }
    if (!retry) return first;
    history.commitAcceptedTarget();
    trials.accept();
    return std::move(*retry);
}

PressureSolveResult solvePressureWithWindContinuation(
        VentilationNetwork& network,
        const SimulationConstants& constants,
        std::ostream& logs,
        bool refinePressure,
        const std::vector<std::string>& windKeys,
        simulation::TimestepSolveMetrics* metrics) {
    auto& history = network.windPressureHistory();
    history.prepare(network.getGraph(), network.getKeyToVertex(), windKeys);
    auto result = runWindPressureContinuation(
        network.getGraph(),
        network.getKeyToVertex(),
        history,
        logs,
        refinePressure,
        [&](bool refine) {
            return network.solvePressureDetailed(constants, logs, refine);
        },
        metrics);
    if (!result.accepted) {
        network.setLastPressureConverged(false);
    }
    return result;
}

} // namespace ventilation
