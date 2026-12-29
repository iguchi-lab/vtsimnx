#pragma once
#include "core/people.h"

#include <Eigen/Dense>
#include <Eigen/SparseLU>
#include <algorithm>
#include <cmath>
#include <optional>
#include <vector>

namespace ThermalSolverLinearDirect::detail {

// Original linear heat balance after expansion, before nonlinear corrections.
template<class System>
double thermalRowResidual(const System& s, const std::vector<double>& x, std::size_t i) {
    double residual = -s.b[i];
    for (std::size_t k = 0; k < s.A[i].size(); ++k)
        residual += s.A[i][k] * x[s.colIndices[i][k]];
    return residual;
}

// ConstantRowPlan と同じ寿命。固定行 [B W] だけを保存し、空調の行置換を
// 含む [R C] は毎回読む。非対称系なので C = B^T と仮定しない。
class ThermalSchur {
    std::vector<int> rooms_, walls_, local_;
    Eigen::SparseLU<Eigen::SparseMatrix<double>> lu_;
    Eigen::MatrixXd gain_;
    Eigen::VectorXd previous_, history_;
    bool ready_ = false;
    // B changes in the room columns only. Keep the original column and
    // the response to unit slope, avoiding drift across schedule changes.
    struct Response {
        int column;
        double initial,last;
        Eigen::VectorXd base,unit;
    };
    std::vector<Response> response_;

public:
    template<class System, class IsWall>
    bool prepare(const System& s, IsWall eliminate) {
        ready_ = false;
        response_.clear();
        rooms_.clear();
        walls_.clear();
        previous_.resize(0);
        local_.resize(s.b.size());
        for (int i = 0; i < static_cast<int>(s.b.size()); ++i) {
            if (eliminate(i)) {
                local_[i] = -1 - static_cast<int>(walls_.size());
                walls_.push_back(i);
            } else {
                local_[i] = static_cast<int>(rooms_.size());
                rooms_.push_back(i);
            }
        }
        const int r = static_cast<int>(rooms_.size()), w = static_cast<int>(walls_.size());
        // 大規模な密行列の確保を避け、対象外は既存の疎直接法へ。
        if (!r || !w || r > 256 || w > 8000000 / r) return false;
        std::vector<Eigen::Triplet<double>> entries;
        Eigen::MatrixXd b = Eigen::MatrixXd::Zero(w, r);
        for (int i = 0; i < w; ++i) {
            const int row = walls_[i];
            for (std::size_t k = 0; k < s.A[row].size(); ++k) {
                const double value = s.A[row][k];
                if (value == 0.) continue;
                const int j = local_[s.colIndices[row][k]];
                if (j < 0) entries.emplace_back(i, -1-j, value);
                else b(i, j) += value;
            }
        }
        Eigen::SparseMatrix<double> wall(w, w);
        wall.setFromTriplets(entries.begin(), entries.end());
        lu_.compute(wall);
        if (lu_.info() != Eigen::Success) return false;
        gain_ = lu_.solve(b);
        ready_ = gain_.allFinite();
        return ready_;
    }

    template<class Index>
    void bindSources(const Index& row, double sign) {
        if (!ready_) return;
        // Solve once for a unit change in each room's slope. Negative
        // local indices encode eliminated wall rows as -1 - wallIndex.
        for (const auto& source : people::sources()) {
            const int column = local_.at(row.at(source.room));
            if (column < 0) throw std::runtime_error("occupant room eliminated");
            Eigen::VectorXd rhs = Eigen::VectorXd::Zero(walls_.size());
            for (auto [receiver, weight] : source.weights) {
                const int index = local_.at(row.at(receiver));
                if (index < 0) rhs[-1 - index] += sign * weight;
            }
            response_.push_back({column, source.slope, source.slope, gain_.col(column), lu_.solve(rhs)});
        }
    }

    // The wall block survives changes to room coefficients. The reduced
    // factor, in contrast, belongs to one fixed matrix and its RHS columns.
    using ReducedFactor = std::optional<Eigen::FullPivLU<Eigen::MatrixXd>>;

    void refreshSourceColumns() {
        for (size_t k = 0; k < response_.size(); ++k) {
            auto& response = response_[k];
            const double slope = people::sources()[k].slope;
            if (response.last == slope) continue;
            gain_.col(response.column) = response.base + (slope - response.initial) * response.unit;
            response.last = slope;
        }
    }

    template<class System>
    bool reduce(const System& s, Eigen::MatrixXd* small, Eigen::VectorXd& rhs) {
        if (!ready_) return false;
        const int r = static_cast<int>(rooms_.size()), w = static_cast<int>(walls_.size());
        refreshSourceColumns();
        Eigen::VectorXd d(w);
        for (int i = 0; i < w; ++i) d[i] = s.b[walls_[i]];
        if (previous_.size() != w || !(previous_.array() == d.array()).all()) {
            history_ = lu_.solve(d);
            if (!history_.allFinite()) {
                previous_.resize(0);
                return false;
            }
            previous_ = d;
        }
        if (small) small->setZero(r, r);
        rhs.resize(r);
        for (int i = 0; i < r; ++i) {
            const int row = rooms_[i];
            rhs[i] = s.b[row];
            for (std::size_t k = 0; k < s.A[row].size(); ++k) {
                const double value = s.A[row][k];
                if (value == 0.) continue;
                const int j = local_[s.colIndices[row][k]];
                if (j < 0) rhs[i] -= value * history_[-1-j];
                if (!small) continue;
                if (j >= 0) (*small)(i, j) += value;
                else small->row(i) -= value * gain_.row(-1-j);
            }
        }
        return true;
    }

    // Expand only with the history belonging to the most recent reduction.
    bool expand(const Eigen::VectorXd& air, std::vector<double>& x) const {
        if (!ready_ || air.size() != static_cast<int>(rooms_.size()) ||
            previous_.size() != static_cast<int>(walls_.size())) return false;
        const Eigen::VectorXd wall = history_ - gain_ * air;
        if (!air.allFinite() || !wall.allFinite()) return false;
        x.resize(local_.size());
        for (std::size_t i = 0; i < rooms_.size(); ++i) x[rooms_[i]] = air[i];
        for (std::size_t i = 0; i < walls_.size(); ++i) x[walls_[i]] = wall[i];
        return true;
    }

    template<class System>
    bool solve(const System& s, std::vector<double>& x, double tolerance) {
        ReducedFactor factor;
        return solveColumn(s, x, tolerance, factor);
    }

    template<class System>
    bool solveColumn(const System& s, std::vector<double>& x, double tolerance, ReducedFactor& factor) {
        Eigen::MatrixXd small;
        Eigen::VectorXd rhs;
        if (!reduce(s, factor ? nullptr : &small, rhs)) return false;
        if (!factor) factor.emplace(small);
        if (!factor->isInvertible()) return false;
        const Eigen::VectorXd air = factor->solve(rhs);
        if (!expand(air, x)) return false;
        double scale = 1., error = 0.;
        for (std::size_t i = 0; i < x.size(); ++i) {
            const double residual = thermalRowResidual(s, x, i);
            if (!std::isfinite(residual)) return false;
            error = std::max(error, std::abs(residual));
            scale = std::max(scale, std::abs(s.b[i]));
        }
        return error <= 10. * tolerance * scale;
    }
};

} // namespace ThermalSolverLinearDirect::detail
