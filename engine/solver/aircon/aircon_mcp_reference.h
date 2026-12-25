#pragma once

// #769 experiment: fixed-flow sensible heat, one signed load per controller.
// Not called by the production solver. Reuses Eigen; no new dependency.
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace AirconMcpReference {

struct Result {
    Eigen::VectorXd loadW;
    int iterations = 0;
    bool converged = false;
};

// With T_control = freeT + response * q, q > 0 heats and q < 0 cools.
// The fixed bounds are *sensible* capacities only. Zero bound disables that
// mode. This map is equivalent to the two bounded MCP conditions for
// heatingSet < coolingSet. gamma converts K to W.
inline Eigen::VectorXd residual(const Eigen::VectorXd& q,
                                const Eigen::VectorXd& t,
                                const Eigen::VectorXd& heatSet,
                                const Eigen::VectorXd& coolSet,
                                const Eigen::VectorXd& heatMax,
                                const Eigen::VectorXd& coolMax,
                                const Eigen::VectorXd& gamma,
                                const Eigen::MatrixXd& response,
                                Eigen::MatrixXd* jacobian = nullptr) {
    const Eigen::Index n = q.size();
    Eigen::VectorXd r(n);
    if (jacobian) *jacobian = Eigen::MatrixXd::Identity(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        const double h = q[i] + gamma[i] * (heatSet[i] - t[i]);
        const double c = q[i] + gamma[i] * (coolSet[i] - t[i]);
        const double projected = h > 0. ? std::min(h, heatMax[i])
                              : c < 0. ? std::max(c, -coolMax[i]) : 0.;
        r[i] = q[i] - projected;
        const bool partial = (h > 0. && h < heatMax[i]) ||
                             (c < 0. && c > -coolMax[i]);
        if (jacobian && partial) jacobian->row(i) = gamma[i] * response.row(i);
    }
    return r;
}

inline bool validProblem(const Eigen::VectorXd& freeT,
                         const Eigen::MatrixXd& response,
                         const Eigen::VectorXd& heatSet,
                         const Eigen::VectorXd& coolSet,
                         const Eigen::VectorXd& heatMax,
                         const Eigen::VectorXd& coolMax,
                         const Eigen::VectorXd& initial,
                         double toleranceW, int maxIterations) {
    const Eigen::Index n = freeT.size();
    if (n == 0 || response.rows() != n || response.cols() != n ||
        heatSet.size() != n || coolSet.size() != n || heatMax.size() != n ||
        coolMax.size() != n || initial.size() != n ||
        !freeT.allFinite() || !response.allFinite() || !heatSet.allFinite() ||
        !coolSet.allFinite() || !heatMax.allFinite() || !coolMax.allFinite() ||
        !initial.allFinite() || !(toleranceW > 0.) ||
        !std::isfinite(toleranceW) || maxIterations < 0 ||
        (heatSet.array() >= coolSet.array()).any() ||
        (heatMax.array() < 0.).any() || (coolMax.array() < 0.).any() ||
        (response.diagonal().array() <= 0.).any()) return false;
    return true;
}

// Semismooth active-set Newton with a residual-decreasing backtrack.
// No acceptance by iteration change alone: check the projected residual.
// Nonfinite data, singular Jacobian or stalled search returns failure.
inline Result solve(const Eigen::VectorXd& freeT,
                    const Eigen::MatrixXd& response,
                    const Eigen::VectorXd& heatSet,
                    const Eigen::VectorXd& coolSet,
                    const Eigen::VectorXd& heatMax,
                    const Eigen::VectorXd& coolMax,
                    const Eigen::VectorXd& initial,
                    double toleranceW = 1e-7,
                    int maxIterations = 40) {
    Result out;
    if (!validProblem(freeT, response, heatSet, coolSet, heatMax, coolMax, initial,
                      toleranceW, maxIterations)) return out;
    const Eigen::VectorXd gamma = response.diagonal().cwiseInverse();
    if (!gamma.allFinite()) return out;
    out.loadW = initial.cwiseMax(-coolMax).cwiseMin(heatMax);
    for (int i = 0; i <= maxIterations; ++i) {
        out.iterations = i;
        Eigen::MatrixXd j;
        const Eigen::VectorXd t = freeT + response * out.loadW;
        const Eigen::VectorXd r = residual(out.loadW, t, heatSet, coolSet,
                                          heatMax, coolMax, gamma, response, &j);
        if (!r.allFinite() || !t.allFinite()) return out;
        if (r.lpNorm<Eigen::Infinity>() <= toleranceW) {
            out.converged = true;
            return out;
        }
        if (i == maxIterations) return out;
        const Eigen::FullPivLU<Eigen::MatrixXd> lu(j);
        if (!lu.isInvertible()) return out;
        const Eigen::VectorXd step = lu.solve(-r);
        if (!step.allFinite()) return out;
        const double norm = r.stableNorm();
        bool accepted = false;
        for (double alpha = 1.; alpha >= 1. / 1024.; alpha *= .5) {
            const Eigen::VectorXd q = out.loadW + alpha * step;
            const Eigen::VectorXd candidateT = freeT + response * q;
            const Eigen::VectorXd candidateR = residual(q, candidateT, heatSet, coolSet,
                                                        heatMax, coolMax, gamma, response);
            if (candidateR.allFinite() && candidateT.allFinite() &&
                candidateR.stableNorm() < norm) {
                out.loadW = q;
                accepted = true;
                break;
            }
        }
        if (!accepted) return out;
    }
    return out;
}
// Cyclic coordinate updates: solve each controller's scalar bounded
// heat-balance exactly with all other loads fixed. Same bounded problem,
// residual acceptance and iteration limit as semismooth Newton. This is
// an alternative numerical method, not a different equipment model.
inline Result solveCoordinate(const Eigen::VectorXd& freeT,
                              const Eigen::MatrixXd& response,
                              const Eigen::VectorXd& heatSet,
                              const Eigen::VectorXd& coolSet,
                              const Eigen::VectorXd& heatMax,
                              const Eigen::VectorXd& coolMax,
                              const Eigen::VectorXd& initial,
                              double toleranceW = 1e-7,
                              int maxIterations = 40) {
    Result out;
    if (!validProblem(freeT, response, heatSet, coolSet, heatMax, coolMax, initial,
                      toleranceW, maxIterations)) return out;
    const Eigen::VectorXd gamma = response.diagonal().cwiseInverse();
    if (!gamma.allFinite()) return out;
    out.loadW = initial.cwiseMax(-coolMax).cwiseMin(heatMax);
    for (int pass = 0; pass <= maxIterations; ++pass) {
        out.iterations = pass;
        const Eigen::VectorXd t = freeT + response * out.loadW;
        const Eigen::VectorXd r = residual(out.loadW, t, heatSet, coolSet,
                                          heatMax, coolMax, gamma, response);
        if (!t.allFinite() || !r.allFinite()) return out;
        if (r.lpNorm<Eigen::Infinity>() <= toleranceW) {
            out.converged = true;
            return out;
        }
        if (pass == maxIterations) return out;
        for (Eigen::Index i = 0; i < out.loadW.size(); ++i) {
            const double other = freeT[i] + response.row(i).dot(out.loadW)
                               - response(i,i) * out.loadW[i];
            if (!std::isfinite(other)) return out;
            out.loadW[i] = other < heatSet[i] ? std::min(heatMax[i], (heatSet[i]-other)*gamma[i])
                         : other > coolSet[i] ? std::max(-coolMax[i], (coolSet[i]-other)*gamma[i])
                         : 0.;
        }
    }
    return out;
}

} // namespace AirconMcpReference
