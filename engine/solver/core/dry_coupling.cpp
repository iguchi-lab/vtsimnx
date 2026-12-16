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

#include "core/thermal/thermal_direct_internal.h"
#include "core/thermal/thermal_schur.h"

namespace ThermalSolverLinearDirect::detail {
struct DryWallCache {
    ThermalSchur schur;
    int rooms = 0;
    std::uint64_t revision = 0;
    std::vector<std::vector<double>> values;
    std::vector<std::vector<int>> columns;
};
}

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

struct Model {
    const Graph& vg;
    const Graph& tg;
    std::vector<int> pi, ti;  // ventilation vertex -> independent pressure and temperature slots
    std::vector<Vertex> retained, walls;
    std::vector<double> x;
    struct Transport { Edge edge; double volume, ratio; };
    std::vector<Transport> stagedFlows;
    int np = 0, nt = 0;
    Mat conductance;
    Vec load;
    ThermalSolverLinearDirect::detail::LinearSystem& full;
    std::shared_ptr<ThermalSolverLinearDirect::detail::DryWallCache> cache;

    Model(const Graph& vent, ThermalNetwork& thermal)
        : vg(vent), tg(thermal.getGraph()), pi(boost::num_vertices(vg), -1), ti(pi),
          full(thermal.directTContext().dryWorkspace) {}

    bool build(ThermalNetwork& net, Result& result) {
        const auto& keys = net.getKeyToVertex();
        std::vector<int> row(boost::num_vertices(tg), -1);
        std::vector<bool> touchesVent(row.size(), false);
        for (auto v : boost::make_iterator_range(boost::vertices(vg))) {
            auto it = keys.find(vg[v].key);
            if (it == keys.end()) return false;
            if (vg[v].calc_p) pi[v] = np++;
        }
        for (auto e : boost::make_iterator_range(boost::edges(vg))) {
            touchesVent[keys.at(vg[boost::source(e,vg)].key)] = true;
            touchesVent[keys.at(vg[boost::target(e,vg)].key)] = true;
            if (FlowCalculation::resolveFlowLaw(vg[e]) == FlowCalculation::FlowLaw::Unknown)
                return false;
        }
        for (auto v : boost::make_iterator_range(boost::vertices(tg))) {
            if (tg[v].type == "aircon" || tg[v].type == "hrv") return false;
            if (!tg[v].calc_t) continue;
            if (!touchesVent[v] && tg[v].getTypeCode() == VertexProperties::TypeCode::Layer)
                walls.push_back(v);
            else retained.push_back(v);
        }
        nt = static_cast<int>(retained.size());
        result.pressures = np;
        result.temperatures = nt;
        result.walls = static_cast<int>(walls.size());
        if (!nt || nt > 256 || np > 256 || walls.size() > 8000000u / nt) return false;
        const int total = nt + result.walls;
        full.A.resize(total);
        full.colIndices.resize(total);
        full.b.resize(total);
        for (int i = 0; i < total; ++i) {
            const auto v = i < nt ? retained[i] : walls[i-nt];
            full.A[i].clear();
            full.colIndices[i].clear();
            row[v] = i;
            full.b[i] = tg[v].heat_source;
        }
        for (auto v : boost::make_iterator_range(boost::vertices(vg))) {
            const auto thermal = keys.at(vg[v].key);
            if (touchesVent[thermal]) ti[v] = row[thermal];
        }

        // Each parallel edge contributes separately; prepare() sums duplicate entries.
        for (auto e : boost::make_iterator_range(boost::edges(tg))) {
            const auto& ep = tg[e];
            if (ep.type == "advection" || !ep.current_enabled) continue;
            const auto a = boost::source(e,tg), b = boost::target(e,tg);
            if (ep.type == "heat_generation") {
                if (row[a] >= 0) full.b[row[a]] -= ep.current_heat_generation;
                if (row[b] >= 0) full.b[row[b]] += ep.current_heat_generation;
            } else if (ep.type == "conductance") {
                for (Vertex v : {a,b}) {
                    const int i = row[v];
                    if (i < 0) continue;
                    const Vertex w = v == a ? b : a;
                    full.A[i].push_back(ep.conductance);
                    full.colIndices[i].push_back(i);
                    if (row[w] >= 0) {
                        full.A[i].push_back(-ep.conductance);
                        full.colIndices[i].push_back(row[w]);
                    } else full.b[i] += ep.conductance * tg[w].current_t;
                }
            } else return false;
        }

        if (walls.empty()) {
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
        if (saved && saved->rooms == nt && saved->revision == net.getTopologyRevision() &&
            std::equal(full.A.begin()+nt, full.A.end(), saved->values.begin(), saved->values.end()) &&
            std::equal(full.colIndices.begin()+nt, full.colIndices.end(),
                       saved->columns.begin(), saved->columns.end())) {
            result.reusedWallFactor = true;
        } else {
            auto fresh = std::make_shared<ThermalSolverLinearDirect::detail::DryWallCache>();
            if (!fresh->schur.prepare(full, [&](int i) { return i >= nt; })) return false;
            fresh->rooms = nt;
            fresh->revision = net.getTopologyRevision();
            fresh->values.assign(full.A.begin()+nt,full.A.end());
            fresh->columns.assign(full.colIndices.begin()+nt,full.colIndices.end());
            saved = std::move(fresh);
        }
        cache = saved;
        return cache->schur.reduce(full,conductance,load);
    }

    Evaluation evaluate(const Vec& y, Result& result) const {
        ++result.evaluations;
        const int size = np+nt;
        Evaluation out{Vec::Zero(size), Mat::Zero(size,size), conductance, {}, 0, 0};
        out.residual.tail(nt) = conductance * y.tail(nt) - load;
        for (auto e : boost::make_iterator_range(boost::edges(vg))) {
            const auto a = boost::source(e,vg), b = boost::target(e,vg);
            const int i = pi[a], j = pi[b];
            const double ta = ti[a] >= 0 ? y[np+ti[a]] : vg[a].current_t;
            const double tb = ti[b] >= 0 ? y[np+ti[b]] : vg[b].current_t;
            const auto f = branchFlow(vg[e], i >= 0 ? y[i] : vg[a].current_p,
                                      j >= 0 ? y[j] : vg[b].current_p, ta, tb);
            out.signs.push_back((f.volume > 0) - (f.volume < 0));
            const int to = f.volume > 0 ? ti[b] : ti[a];
            const double heatFactor = archenv::SPECIFIC_HEAT_AIR * (tb - ta);
            const bool transport = to >= 0 && std::abs(f.volume) >= archenv::FLOW_RATE_MIN;
            if (transport) out.residual[np+to] += f.mass * heatFactor;
            if (i >= 0) out.residual[i] += f.mass;
            if (j >= 0) out.residual[j] -= f.mass;
            auto add = [&](int p, int t, double sign, double dT) {
                if (p >= 0) {
                    if (i >= 0) out.jac(i,p) += sign*f.dp;
                    if (j >= 0) out.jac(j,p) -= sign*f.dp;
                    if (transport) out.jac(np+to,p) += heatFactor * sign*f.dp;
                }
                if (t >= 0) {
                    if (i >= 0) out.jac(i,np+t) += dT;
                    if (j >= 0) out.jac(j,np+t) -= dT;
                    if (transport) {
                        out.jac(np+to,np+t) += heatFactor * dT;
                        out.frozen(to,t) -= sign * archenv::SPECIFIC_HEAT_AIR * f.mass;
                    }
                }
            };
            add(i, ti[a], 1, f.ts);
            add(j, ti[b], -1, f.tt);
        }
        out.jac.bottomRightCorner(nt,nt) += out.frozen;
        out.mass = np ? out.residual.head(np).lpNorm<Eigen::Infinity>() : 0.;
        out.heat = out.residual.tail(nt).lpNorm<Eigen::Infinity>();
        if (!out.residual.allFinite() || !out.jac.allFinite())
            out.mass = out.heat = INFINITY;
        return out;
    }

    bool checkFull(const Vec& y, Result& result, bool direct) {
        if (direct) stagedFlows.reserve(boost::num_edges(vg));
        if (cache) {
            if (!cache->schur.expand(y.tail(nt),x)) return false;
        } else x.assign(y.data()+np, y.data()+y.size());
        std::vector<double> residual = full.b;
        for (std::size_t i=0; i<x.size(); ++i) {
            if (!std::isfinite(x[i]) || x[i] <= -80 || x[i] >= 120) return false;
            residual[i] *= -1;
            for (std::size_t k=0; k<full.A[i].size(); ++k)
                residual[i] += full.A[i][k] * x[full.colIndices[i][k]];
        }
        for (auto e : boost::make_iterator_range(boost::edges(vg))) {
            const auto a = boost::source(e,vg), b = boost::target(e,vg);
            const double ta = ti[a] >= 0 ? x[ti[a]] : vg[a].current_t;
            const double tb = ti[b] >= 0 ? x[ti[b]] : vg[b].current_t;
            const auto f = branchFlow(vg[e], pi[a]>=0 ? y[pi[a]] : vg[a].current_p,
                                      pi[b]>=0 ? y[pi[b]] : vg[b].current_p,ta,tb);
            if (!std::isfinite(f.volume) || !std::isfinite(f.mass)) return false;
            if (direct) {
                const double ratio = ventilation::flow_curve::runtimeTuning().massBalance
                    ? ventilation::massFlowRatio(FlowCalculation::resolveFlowLaw(vg[e]),f.volume,
                                                 calculateDensity(ta),calculateDensity(tb)) : 1.;
                if (!std::isfinite(ratio)) return false;
                stagedFlows.push_back({e,f.volume,ratio});
            }
            const int to = f.volume > 0 ? ti[b] : ti[a];
            if (to >= 0 && std::abs(f.volume) >= archenv::FLOW_RATE_MIN)
                residual[to] += f.mass * archenv::SPECIFIC_HEAT_AIR * (tb-ta);
        }
        for (double r : residual) {
            if (!std::isfinite(r)) return false;
            result.fullHeatResidual = std::max(result.fullHeatResidual,std::abs(r));
        }
        return result.fullHeatResidual <= heatTol;
    }
};

bool valid(const Vec& y, int nt) {
    const auto t = y.tail(nt);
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
        if (!valid(candidate, model.nt)) continue;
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

Result predict(VentilationNetwork& vent, ThermalNetwork& thermal,
               const SimulationConstants& constants, Method method) {
    Result result;
    if (!constants.pressureCalc || !constants.temperatureCalc || constants.humidityCalc ||
        constants.moistEnthalpyEnabled) return result;
    auto& graph = vent.getGraph();
    const bool direct = method == Method::DirectNewton;
    if (direct && (!(constants.ventilationTolerance > 0) ||
                   !(effectiveThermalBalanceToleranceW(constants) > 0))) return result;
    ventilation::flow_curve::applySimulationTuning(constants);
    Model model(graph,thermal);
    if (!model.build(thermal,result)) return result;
    const int n = model.nt, np = model.np;
    Vec y(np+n);
    for (auto v : boost::make_iterator_range(boost::vertices(graph)))
        if (model.pi[v] >= 0) y[model.pi[v]] = graph[v].current_p;
    for (int i=0;i<n;++i) y[np+i] = thermal.getGraph()[model.retained[i]].current_t;
    if (!valid(y,n)) return result;
    auto ev = model.evaluate(y,result);
    struct Point { Vec g, r; };
    std::vector<Point> history;
    std::vector<int> previous;
    for (int it=0; it<=100; ++it) {
        result.iterations = it;
        result.massResidual = ev.mass;
        result.heatResidual = ev.heat;
        if (!std::isfinite(ev.norm())) return result;
        const bool withinPressure = !direct ||
            ev.mass <= constants.ventilationTolerance * archenv::DENSITY_DRY_AIR;
        const bool withinHeat = !direct || ev.heat <= effectiveThermalBalanceToleranceW(constants);
        if (ev.norm() <= 1. && withinPressure && withinHeat) {
            if (!model.checkFull(y,result,direct)) return result;
            if (direct) {
                // A zero residual alone does not identify an unanchored network.
                if (result.fullHeatResidual > effectiveThermalBalanceToleranceW(constants) ||
                    !ev.jac.fullPivLu().isInvertible()) return result;
                auto& ctx = thermal.directTContext();
                ThermalSolverLinearDirect::detail::ensureThermalTopology(thermal,ctx);
                if (ctx.topology.parameterIndexToVertex.size() != model.x.size()) return result;
                // No writes to either physical state until the full candidate is checked.
                ctx.system.constantRows.valid = false;
                ctx.solutionReuse.valid = false;
                ctx.postprocessReuse.valid = false;
                ctx.topology.moist.enabled = false;
                auto& tg = thermal.getGraph();
                for (int i=0; i<n; ++i) tg[model.retained[i]].current_t = model.x[i];
                for (std::size_t i=0; i<model.walls.size(); ++i)
                    tg[model.walls[i]].current_t = model.x[n+i];
                for (const auto& f : model.stagedFlows) {
                    graph[f.edge].flow_rate = f.volume;
                    graph[f.edge].advection_density_ratio = f.ratio;
                }
            }
            for (auto v : boost::make_iterator_range(boost::vertices(graph))) {
                if (model.pi[v]>=0) graph[v].current_p=y[model.pi[v]];
                if (model.ti[v]>=0) graph[v].current_t=y[np+model.ti[v]];
            }
            if (direct) {
                vent.refreshDensityCache();
                vent.setLastPressureConverged(true);
                thermal.syncFlowRatesFromVentilationNetwork(vent);
                // The outer accepted-state check computes heat rates and thermal diagnostics.
            }
            result.accepted = true;
            return result;
        }
        if (it == 100) break;
        if (method == Method::Newton || direct) {
            if (!improve(model,y,ev,np+n,result)) return result;
            continue;
        }
        for (int k=0; ev.mass > massTol; ++k)
            if (k >= 50 || !improve(model,y,ev,np,result)) return result;
        Eigen::FullPivLU<Mat> lu(ev.frozen);
        if (!lu.isInvertible()) return result;
        Vec r = lu.solve(-ev.residual.tail(n));
        Vec plain = y;
        plain.tail(n) += r;
        if (!valid(plain,n)) return result;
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
                if (valid(trial,n)) {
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

bool tryPrediction(VentilationNetwork& vent, ThermalNetwork& thermal,
                   const SimulationConstants& constants, std::ostream& logs) {
    const char* raw = std::getenv("VTSIMNX_BETA_COUPLING");
    if (!raw) return false;
    const std::string_view mode(raw);
    const bool direct = mode == "newton_direct";
    if (!direct && mode != "newton" && mode != "anderson" && mode != "picard") return false;
    const auto result = predict(vent, thermal, constants, direct ? Method::DirectNewton : mode == "newton" ? Method::Newton :
        (mode == "anderson" ? Method::Anderson : Method::Picard));
    if (constants.logVerbosity > 0)
        logs << "[beta-coupling] " << mode << " accepted=" << result.accepted
             << " iterations=" << result.iterations << " evaluations=" << result.evaluations
             << " accelerated=" << result.accelerated
             << " p=" << result.pressures << " t=" << result.temperatures
             << " walls=" << result.walls << " reused=" << result.reusedWallFactor
             << " fullHeat=" << result.fullHeatResidual << " direct=" << (direct && result.accepted) << '\n';
    return direct && result.accepted;
}
} // namespace beta_coupling
