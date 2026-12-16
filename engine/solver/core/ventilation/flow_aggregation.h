#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace ventilation {

// One workspace per network. Only the assignment of branches to directed
// pairs survives between evaluations. Never cache pressures or flows.
class FlowAggregation {
    using Index = std::size_t;
    using Pair = std::pair<Index, Index>;
    struct Totals { double volume = 0.0, mass = 0.0; };
    std::vector<std::string> keys_;
    std::vector<Pair> edges_;
    std::vector<Index> slots_;
    std::vector<Pair> pairs_;
    std::vector<Totals> totals_;
    std::vector<double> balances_;
    bool dirty_ = true;

    void rebuild() {
        // Match FlowRateMap order even if vertex order differs. Parallel
        // branches still enter each sum in the original graph traversal order.
        auto less = [&](Pair a, Pair b) {
            if (keys_[a.first] != keys_[b.first]) return keys_[a.first] < keys_[b.first];
            return keys_[a.second] < keys_[b.second];
        };
        std::map<Pair, Index, decltype(less)> order(less);
        for (auto edge : edges_) order.emplace(edge, 0);
        pairs_.clear();
        for (auto& item : order) {
            item.second = pairs_.size();
            pairs_.push_back(item.first);
        }
        slots_.clear();
        for (auto edge : edges_) slots_.push_back(order.at(edge));
        dirty_ = false;
    }

public:
    void begin(Index nodes, Index edges) {
        dirty_ = dirty_ || nodes != keys_.size() || edges != edges_.size();
        keys_.resize(nodes);
        edges_.resize(edges);
    }
    void node(Index i, const std::string& key) {
        if (keys_[i] != key) {
            keys_[i] = key;
            dirty_ = true;
        }
    }
    void edge(Index i, Index from, Index to) {
        if (edges_[i] != Pair{from, to}) {
            edges_[i] = {from, to};
            dirty_ = true;
        }
    }
    void reset() {
        if (dirty_) rebuild();
        totals_.assign(pairs_.size(), Totals{});
        balances_.assign(keys_.size(), 0.0);
    }
    void add(Index i, double volume, double mass) {
        auto& t = totals_[slots_[i]];
        t.volume += volume;
        t.mass += mass;
    }
    template<class Flows, class Balances>
    void finish(bool mass, Flows& flows, Balances& balances) {
        for (Index i = 0; i < pairs_.size(); ++i) {
            const auto [s, t] = pairs_[i];
            flows.emplace_hint(flows.end(), std::make_pair(keys_[s], keys_[t]), totals_[i].volume);
            const double q = mass ? totals_[i].mass : totals_[i].volume;
            if (q == 0.0) continue;
            balances_[s] -= q;
            balances_[t] += q;
        }
        for (Index i = 0; i < keys_.size(); ++i) balances.emplace(keys_[i], balances_[i]);
    }
};

} // namespace ventilation
