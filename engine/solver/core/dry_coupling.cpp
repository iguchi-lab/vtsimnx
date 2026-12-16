#include "core/dry_coupling.h"
#include "core/ventilation/flow_jacobian.h"
#include "core/ventilation/mass_flow.h"
#include "core/ventilation/pressure_solver.h"
#include <Eigen/Dense>
#include <boost/range/iterator_range.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string_view>

namespace beta_coupling {

Flow branchFlow(const EdgeProperties& e, double ps, double pt, double ts, double tt) {
    using FlowCalculation::FlowLaw;
    const auto law = FlowCalculation::resolveFlowLaw(e);
    const double rs = calculateDensity(ts), rt = calculateDensity(tt);
    const double ds = -rs / (ts + 273.15), dt = -rt / (tt + 273.15);
    const double z = (ps - rs * archenv::GRAVITY * e.h_from)
                   - (pt - rt * archenv::GRAVITY * e.h_to);
    const auto& tuning = ventilation::flow_curve::runtimeTuning();
    const double rk = ventilation::coefficientDensity(z, rs, rt);
    const double q = FlowCalculation::calculateUnifiedFlow(z, e, law, rk);
    const double slope = FlowJacobianCommon::calculateJacobian(z, e, law, rk);
    const double rho = archenv::DENSITY_DRY_AIR * (tuning.massBalance
        ? ventilation::massFlowRatio(law, q, rs, rt) : 1.0);
    const double m = rho * q, dp = rho * slope;
    Flow f{q, m, dp, -dp * archenv::GRAVITY * e.h_from * ds,
                      dp * archenv::GRAVITY * e.h_to * dt};
    if (tuning.massBalance && law != FlowLaw::FixedVolume) {
        // Fan flow can be positive at negative pressure. Advected mass uses sign(q).
        if (q >= 0) f.ts += ds * q;
        else f.tt += dt * q;
        if (tuning.openingDensityUpwind &&
            (law == FlowLaw::SimpleOpening || law == FlowLaw::PressureLoss)) {
            if (z >= 0) f.ts -= 0.5 * m * ds / rk;
            else f.tt -= 0.5 * m * dt / rk;
        }
    }
    return f;
}

namespace {
using Vec = Eigen::VectorXd;
using Mat = Eigen::MatrixXd;
constexpr double massTol = 1e-9, heatTol = 1e-5;

struct Evaluation {
    Vec residual;
    Mat jac, frozen;
    std::vector<int> signs;
    double mass, heat;
    double norm() const { return std::max(mass / massTol, heat / heatTol); }
};

// Only rooms with both pressure and temperature unknowns are admitted.
// A capacity edge to a previous-temperature node is an ordinary conductance.
struct Model {
    const Graph& vg;
    std::vector<Vertex> rooms;
    std::vector<int> index;
    Mat conductance;
    Vec load;

    explicit Model(const Graph& graph) : vg(graph), index(boost::num_vertices(graph), -1) {}

    bool build(const ThermalNetwork& net) {
        const auto& tg = net.getGraph();
        const auto& keys = net.getKeyToVertex();
        std::vector<int> ti(boost::num_vertices(tg), -1);
        for (auto v : boost::make_iterator_range(boost::vertices(vg))) {
            auto it = keys.find(vg[v].key);
            if (it == keys.end() || vg[v].calc_p != tg[it->second].calc_t) return false;
            if (!vg[v].calc_p) continue;
            index[v] = ti[it->second] = static_cast<int>(rooms.size());
            rooms.push_back(v);
        }
        const int n = static_cast<int>(rooms.size());
        if (n == 0 || n > 32) return false;
        conductance = Mat::Zero(n,n);
        load = Vec::Zero(n);
        for (auto v : boost::make_iterator_range(boost::vertices(tg))) {
            if (tg[v].type == "aircon" || tg[v].type == "hrv") return false;
            if (tg[v].calc_t && ti[v] < 0) return false;
            if (ti[v] >= 0) load[ti[v]] = tg[v].heat_source;
        }
        for (auto e : boost::make_iterator_range(boost::edges(tg))) {
            const auto& ep = tg[e];
            if (ep.type == "advection" || !ep.current_enabled) continue;
            const auto a = boost::source(e,tg), b = boost::target(e,tg);
            if (ep.type == "heat_generation") {
                if (ti[a] >= 0) load[ti[a]] -= ep.current_heat_generation;
                if (ti[b] >= 0) load[ti[b]] += ep.current_heat_generation;
            } else if (ep.type == "conductance") {
                for (Vertex v : {a,b}) {
                    const int i = ti[v];
                    if (i < 0) continue;
                    const Vertex w = v == a ? b : a;
                    conductance(i,i) += ep.conductance;
                    if (ti[w] >= 0) conductance(i,ti[w]) -= ep.conductance;
                    else load[i] += ep.conductance * tg[w].current_t;
                }
            } else return false;
        }
        for (auto e : boost::make_iterator_range(boost::edges(vg)))
            if (FlowCalculation::resolveFlowLaw(vg[e]) == FlowCalculation::FlowLaw::Unknown)
                return false;
        return true;
    }

    Evaluation evaluate(const Vec& y, Result& result) const {
        ++result.evaluations;
        const int n = static_cast<int>(rooms.size());
        Evaluation out{Vec::Zero(2*n), Mat::Zero(2*n,2*n), conductance, {}, 0, 0};
        out.residual.tail(n) = conductance * y.tail(n) - load;
        for (auto e : boost::make_iterator_range(boost::edges(vg))) {
            const auto a = boost::source(e,vg), b = boost::target(e,vg);
            const int i = index[a], j = index[b];
            const double ta = i >= 0 ? y[n+i] : vg[a].current_t;
            const double tb = j >= 0 ? y[n+j] : vg[b].current_t;
            const auto f = branchFlow(vg[e], i >= 0 ? y[i] : vg[a].current_p,
                                      j >= 0 ? y[j] : vg[b].current_p, ta, tb);
            out.signs.push_back((f.volume > 0) - (f.volume < 0));
            const int to = f.volume > 0 ? j : i;
            const double heatFactor = archenv::SPECIFIC_HEAT_AIR * (tb - ta);
            const bool transport = to >= 0 && std::abs(f.volume) >= archenv::FLOW_RATE_MIN;
            if (transport) out.residual[n+to] += f.mass * heatFactor;
            if (i >= 0) out.residual[i] += f.mass;
            if (j >= 0) out.residual[j] -= f.mass;
            auto add = [&](int k, double sign, double dT) {
                if (k < 0) return;
                if (i >= 0) {
                    out.jac(i,k) += sign*f.dp;
                    out.jac(i,n+k) += dT;
                }
                if (j >= 0) {
                    out.jac(j,k) -= sign*f.dp;
                    out.jac(j,n+k) -= dT;
                }
                if (transport) {
                    out.jac(n+to,k) += heatFactor * sign*f.dp;
                    out.jac(n+to,n+k) += heatFactor * dT;
                    out.frozen(to,k) -= sign * archenv::SPECIFIC_HEAT_AIR * f.mass;
                }
            };
            add(i, 1, f.ts);
            add(j, -1, f.tt);
        }
        out.jac.bottomRightCorner(n,n) += out.frozen;
        out.mass = out.residual.head(n).lpNorm<Eigen::Infinity>();
        out.heat = out.residual.tail(n).lpNorm<Eigen::Infinity>();
        if (!out.residual.allFinite() || !out.jac.allFinite())
            out.mass = out.heat = INFINITY;
        return out;
    }
};

bool valid(const Vec& y) {
    const auto t = y.tail(y.size()/2);
    return y.allFinite() && t.minCoeff() > -80 && t.maxCoeff() < 120;
}

bool improve(const Model& model, Vec& y, Evaluation& ev, int size, Result& result) {
    Eigen::FullPivLU<Mat> lu(ev.jac.topLeftCorner(size,size));
    if (!lu.isInvertible()) return false;
    const Vec d = lu.solve(-ev.residual.head(size));
    const bool coupled = size == y.size();
    for (double scale = 1.; scale >= 1./65536; scale *= 0.5) {
        Vec candidate = y;
        candidate.head(size) += scale*d;
        if (!valid(candidate)) continue;
        auto trial = model.evaluate(candidate,result);
        if (coupled ? trial.norm() < ev.norm() : trial.mass < ev.mass) {
            y.swap(candidate);
            ev = std::move(trial);
            return true;
        }
    }
    return false;
}
} // namespace

Result predict(VentilationNetwork& vent, const ThermalNetwork& thermal,
               const SimulationConstants& constants, Method method) {
    Result result;
    if (!constants.pressureCalc || !constants.temperatureCalc || constants.humidityCalc ||
        constants.moistEnthalpyEnabled) return result;
    auto& graph = vent.getGraph();
    Model model(graph);
    if (!model.build(thermal)) return result;
    const int n = static_cast<int>(model.rooms.size());
    Vec y(2*n);
    for (int i=0; i<n; ++i) {
        y[i] = graph[model.rooms[i]].current_p;
        y[n+i] = graph[model.rooms[i]].current_t;
    }
    if (!valid(y)) return result;
    auto ev = model.evaluate(y,result);
    struct Point { Vec g, r; };
    std::vector<Point> history;
    std::vector<int> previous;
    for (int it=0; it<=100; ++it) {
        result.iterations = it;
        result.massResidual = ev.mass;
        result.heatResidual = ev.heat;
        if (!std::isfinite(ev.norm())) return result;
        if (ev.norm() <= 1.) {
            for (int i=0; i<n; ++i) {
                graph[model.rooms[i]].current_p = y[i];
                graph[model.rooms[i]].current_t = y[n+i];
            }
            result.accepted = true;
            return result;
        }
        if (it == 100) break;
        if (method == Method::Newton) {
            if (!improve(model,y,ev,2*n,result)) return result;
            continue;
        }
        for (int k=0; ev.mass > massTol; ++k)
            if (k >= 50 || !improve(model,y,ev,n,result)) return result;
        Eigen::FullPivLU<Mat> lu(ev.frozen);
        if (!lu.isInvertible()) return result;
        Vec r = lu.solve(-ev.residual.tail(n));
        Vec plain = y;
        plain.tail(n) += r;
        if (!valid(plain)) return result;
        auto next = model.evaluate(plain,result);
        if (method == Method::Anderson) {
            if (previous != ev.signs) history.clear();
            previous = ev.signs;
            history.push_back({plain.tail(n), r});
            if (history.size() > 3) history.erase(history.begin());
            const int m = static_cast<int>(history.size()) - 1;
            if (m > 0) {
                Mat dr(n,m), dg(n,m);
                for (int k=0; k<m; ++k) {
                    dr.col(k) = history[k+1].r - history[k].r;
                    dg.col(k) = history[k+1].g - history[k].g;
                }
                auto qr = dr.colPivHouseholderQr();
                qr.setThreshold(1e-10);
                Vec trial = plain;
                trial.tail(n) -= dg * qr.solve(r);
                if (valid(trial)) {
                    auto test = model.evaluate(trial,result);
                    if (test.signs == previous && test.norm() < next.norm()) {
                        ++result.accelerated;
                        y.swap(trial);
                        ev = std::move(test);
                        continue;
                    }
                }
                history.clear();
            }
        }
        y.swap(plain);
        ev = std::move(next);
    }
    return result;
}

void tryPrediction(VentilationNetwork& vent, const ThermalNetwork& thermal,
                   const SimulationConstants& constants, std::ostream& logs) {
    const char* raw = std::getenv("VTSIMNX_BETA_COUPLING");
    if (!raw) return;
    const std::string_view mode(raw);
    if (mode != "newton" && mode != "anderson" && mode != "picard") return;
    const auto result = predict(vent, thermal, constants, mode == "newton" ? Method::Newton :
        (mode == "anderson" ? Method::Anderson : Method::Picard));
    if (constants.logVerbosity > 0)
        logs << "[beta-coupling] " << mode << " accepted=" << result.accepted
             << " iterations=" << result.iterations << " evaluations=" << result.evaluations
             << " accelerated=" << result.accelerated << '\n';
}
} // namespace beta_coupling
