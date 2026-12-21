#include "core/ventilation/newton_branches.h"
#include <cmath>
#include <limits>
#include <iostream>
#include <memory>
#include <sstream>
#include <vector>

#include "core/ventilation/pressure_native_constraints.h"
#include "core/ventilation/edge_mutation_guard.h"
#include "archenv/include/archenv.h"

double calculateDensity(double temperature) {
    return archenv::STANDARD_ATMOSPHERIC_PRESSURE /
        (archenv::GAS_CONSTANT_DRY_AIR * (temperature + 273.15));
}

namespace {
using ventilation::native_pressure::ProblemBuilder;
int failures = 0;
void check(bool ok, const char* message) {
    if (!ok) { ++failures; std::cerr << message << '\n'; }
}
void near(double a, double b, double tol, const char* message) {
    check(std::isfinite(a) && std::abs(a-b) <= tol, message);
}

struct Network {
    Graph graph;
    std::vector<int> indices;
    std::vector<std::vector<Edge>> incident;
    std::vector<double> pressures;
    std::vector<double> density;
    explicit Network(int n) : indices(n), incident(n), pressures(n), density(n) {
        for (int i = 0; i < n; ++i) {
            auto v = boost::add_vertex(graph);
            indices[i] = i;
            pressures[i] = 20.0 - i * 0.1;
            graph[v].current_p = pressures[i];
            graph[v].current_t = 20.0 + i * 0.2;
            density[i] = calculateDensity(graph[v].current_t);
        }
    }
    Edge add(int s, int t, bool fixed = false) {
        EdgeProperties ep{};
        ep.type = fixed ? "fixed_flow" : "gap";
        ep.a = .002; ep.n = 2.0; ep.current_vol = .03;
        ep.h_from = ep.h_to = .5;
        auto e = boost::add_edge(s, t, ep, graph).first;
        incident[s].push_back(e); incident[t].push_back(e);
        return e;
    }
};

void checkResidual(Network& n, const std::vector<Vertex>& group, bool node) {
    ProblemBuilder sparse;
    sparse.addFlowBalance(group, node, n.graph, n.indices, n.incident, &n.density, n.pressures);
    check(sparse.view().residuals.size() == 1, "one balance residual");
    const auto& row = sparse.view().residuals.at(0);
    const auto& blocks = row.parameters;
    std::vector<const double*> params(blocks.begin(), blocks.end());
    std::vector<double> jac(blocks.size());
    std::vector<double*> jp;
    for (auto& x : jac) jp.push_back(&x);
    double r = 0;
    row.evaluate(params.data(), &r, jp.data());
    for (size_t i = 0; i < blocks.size(); ++i) {
        check(sparse.view().parameters.at(i).size == 1, "scalar block size");
        const double old = *blocks[i], h = 1e-5;
        double plus, minus;
        *blocks[i] = old+h; row.evaluate(params.data(), &plus, nullptr);
        *blocks[i] = old-h; row.evaluate(params.data(), &minus, nullptr);
        *blocks[i] = old;
        near(jac[i], (plus-minus)/(2*h), 1e-8, "independent finite difference");
        jp[i] = nullptr;
        double r_partial = 0;
        row.evaluate(params.data(), &r_partial, jp.data());
        near(r_partial, r, 1e-14, "partial null Jacobian block supported");
        jp[i] = &jac[i];
    }
}

void checkNativeAssembly() {
    // Anchored gap chain: independent known solution 20/10 Pa and
    // .002 sqrt(10) m^3/s.
    Network n(4);
    for (int i=0;i<2;++i) n.graph[i].calc_p=true;
    n.graph[2].calc_p=n.graph[3].calc_p=false;
    n.graph[2].current_p=30.; n.graph[3].current_p=0.;
    n.indices[2]=n.indices[3]=-1;
    n.pressures[0]=18.; n.pressures[1]=12.;
    std::fill(n.density.begin(),n.density.end(),1.2);
    n.add(2,0); n.add(0,1); n.add(1,3);
    ventilation::native_pressure::ProblemBuilder native;
    for (Vertex node : {Vertex(0), Vertex(1)}) {
        native.addFlowBalance({node},true,n.graph,n.indices,n.incident,&n.density,n.pressures);
    }
    std::ostringstream lb;
    native.addGaugeAnchors(n.graph,n.indices,n.pressures,&n.incident,lb);
    ventilation::PressureNewtonOptions options;
    options.residualTol=1e-13; options.maxIterations=100; options.damped=true;
    auto result=ventilation::solvePressureNewton(native.view(),options);
    check(result.finished,"native anchored pressure reaches unchanged strict residual");
    near(n.pressures[0],20.,1e-9,"native chain pressure A");
    near(n.pressures[1],10.,1e-9,"native chain pressure B");
    near(.002*std::sqrt(n.pressures[0]-n.pressures[1]),.002*std::sqrt(10.),1e-13,"native chain physical flow");
    // Floating pair with fixed return flow. Gauge fixes only the reference,
    // not the second pressure or either node's balance.
    Network floatNet(2);
    floatNet.graph[0].calc_p=floatNet.graph[1].calc_p=true;
    floatNet.graph[0].key="float0"; floatNet.graph[1].key="float1";
    floatNet.pressures={9.,2.};
    floatNet.density={1.2,1.2};
    floatNet.add(0,1);
    auto returned=floatNet.add(1,0,true); floatNet.graph[returned].current_vol=.006;
    ventilation::native_pressure::ProblemBuilder nb;
    for (Vertex v : {Vertex(0),Vertex(1)}) {
        nb.addFlowBalance({v},true,floatNet.graph,floatNet.indices,floatNet.incident,
            &floatNet.density,floatNet.pressures);
    }
    std::ostringstream ld;
    nb.addGaugeAnchors(floatNet.graph,floatNet.indices,floatNet.pressures,&floatNet.incident,ld);
    check(nb.view().residuals.size()==3,"floating gauge produces one scalar row");
    auto deferred=nb.view();
    // Copy the view into a cache, destroy the builder, retain the core through
    // the evaluator lifetime. Non-owning graph and pressure storage stay alive.
    std::unique_ptr<ventilation::PressureNewtonCache> cache;
    {
        auto copy=nb;
        cache=std::make_unique<ventilation::PressureNewtonCache>(copy.view());
    }
    nb=ventilation::native_pressure::ProblemBuilder{};
    const auto solved=cache->solve(options);
    check(solved.finished,"native floating pressure reaches unchanged strict residual");
    near(floatNet.pressures[0],9.,1e-12,"native preserved floating gauge");
    near(floatNet.pressures[1],0.,1e-9,"native floating physical pressure difference");
    near(.002*std::sqrt(floatNet.pressures[0]-floatNet.pressures[1]),.006,1e-13,"native both-node balance");
    // A changed seed must not change the original gauge target.
    floatNet.pressures[0]=7.; floatNet.pressures[1]=1.;
    check(ventilation::solvePressureNewton(deferred,options).finished,"restart uses original gauge");
    near(floatNet.pressures[0],9.,1e-10,"restarted gauge target unchanged");
    near(floatNet.pressures[1],0.,1e-6,"restarted floating root");

    // Aggregation and constant-flow residuals retain their original topology
    // and parameter-free rows, including inconsistent fixed-only components.
    Network g(4);
    g.add(0,1); g.add(1,2); g.add(2,3,true);
    g.indices[1]=0; g.indices[2]=-1; g.indices[3]=3;
    g.graph[0].calc_p=g.graph[1].calc_p=g.graph[3].calc_p=true;
    g.graph[2].calc_p=false;
    ProblemBuilder ng;
    ng.addFlowBalance({0,1},false,g.graph,g.indices,g.incident,&g.density,g.pressures);
    ng.addFlowBalance({3},true,g.graph,g.indices,g.incident,&g.density,g.pressures);
    std::ostringstream lf;
    ng.addGaugeAnchors(g.graph,g.indices,g.pressures,&g.incident,lf);
    check(ng.view().residuals.size()==2 && ng.view().residuals[1].parameters.empty(),"native constant row retained");
}
}

int main() {
    checkNativeAssembly();
    {
        // Very different row scales exercise the damped augmented system.
        auto residual = [](double const* const* x, double* r, double** j) {
                r[0] = 1e-6 * (x[0][0] - 5.0);
            r[1] = 1000. * (x[1][0] + 2.0);
            if (j && j[0]) { j[0][0] = 1e-6; j[0][1] = 0.; }
            if (j && j[1]) { j[1][0] = 0.; j[1][1] = 1000.; }
            return true;
        };
        double a = 0., b = 0.;
        ventilation::PressureNewtonProblem p;
        p.parameters = {{&a}, {&b}};
        p.residuals.push_back({2, {&a, &b}, residual, nullptr, false});
        ventilation::PressureNewtonOptions options;
        options.damped = true;
        options.residualTol = 1e-13;
        options.maxIterations = 1;
        const auto polished = ventilation::solvePressureNewton(p, options);
        check(polished.usable && polished.finished,
              "last permitted iteration performs strict undamped polish");
        near(a, 5., 1e-7, "one-step polish reaches weak known pressure");
        near(b, -2., 1e-12, "one-step polish reaches strong known pressure");
        a = b = 0.;
        options.maxIterations = 100;
        const auto solved = ventilation::solvePressureNewton(p, options);
        check(solved.finished, "damped solve converges to unchanged residual tolerance");
        near(a, 5., 1e-7, "weak row reaches known pressure");
        near(b, -2., 1e-12, "strong row reaches known pressure");
    }
    {
        // Near the precision limit, the nonorthogonal residual model
        // must use the pressure actually stored after each update.
        auto residual = [](double const* const* x, double* r, double** j) {
            const double ulp=std::nextafter(1.5,2.)-1.5;
            const double a=(x[0][0]-1.5)/ulp, b=(x[1][0]-1.5)/ulp;
            r[0] = 1e-11*(a-.9*b-2.1);
            r[1] = 1e-13*(b-1.);
            if (j && j[0]) { j[0][0]=1e-11/ulp; j[0][1]=0.; }
            if (j && j[1]) { j[1][0]=-.9e-11/ulp; j[1][1]=1e-13/ulp; }
            return true;
        };
        const double ulp=std::nextafter(1.5,2.)-1.5;
        double a=1.5+20.*ulp,b=1.5+20.*ulp;
        ventilation::PressureNewtonProblem p;
        p.parameters = {{&a}, {&b}};
        p.residuals.push_back({2, {&a, &b}, residual, nullptr, false});
        ventilation::PressureNewtonOptions options;
        options.damped=true;
        options.residualTol=1e-13;
        options.maxIterations=100;
        const auto solved=ventilation::solvePressureNewton(p,options);
        check(solved.finished,"coupled rounded realization meets unchanged target");
        double r[2];
        const double* point[] = {&a, &b};
        check(residual(point,r,nullptr),"rounded coupled point evaluates");
        for (double v:r) check(std::abs(v)<=options.residualTol,"rounded actual residual");
    }
    {
        Network n(3);
        n.indices[2] = -1;
        n.add(0, 1);
        auto other = n.add(0, 1);
        n.graph[other].a = .007;
        n.add(1, 0);
        n.add(1, 2);
        n.add(0, 1, true);
        ProblemBuilder builder;
        for (Vertex v : {Vertex(1), Vertex(0)})
            builder.addFlowBalance({v}, true, n.graph, n.indices, n.incident, &n.density, n.pressures);
        const auto& rows = builder.view().residuals;
        ventilation::BranchRegistry registry;
        std::vector<std::vector<int>> slots;
        std::vector<std::vector<double*>> params(rows.size());
        std::vector<const ventilation::NewtonBalance*> balances;
        int reads = 0;
        for (size_t i = 0; i < rows.size(); ++i) {
            auto* cost = rows[i].balance;
            if (!cost) return 1;
            balances.push_back(cost);
            params[i] = rows[i].parameters;
            slots.push_back(cost->bindBranches(registry, params[i]));
            for (int slot : slots.back()) reads += slot < 0;
        }
        check(registry.size() == 3 && reads == 3, "share only the three independent internal branches");
        std::vector<ventilation::BranchValue> values(registry.size());
        for (double pressure : {19.0, 21.0, 19.9}) {
            n.pressures[0] = pressure;
            n.density[0] += 0.01;
            for (bool withJac : {false, true}) {
                for (size_t i = 0; i < rows.size(); ++i) {
                    double r = 0, ref = 0, a[2]{}, b[2]{};
                    double* ja[] = {a, a+1};
                    double* jb[] = {b, b+1};
                    check(params[i].size() == 2, "two pressure parameters");
                    if (params[i].size() != 2) return 1;
                    check(balances[i]->evaluateNewton(params[i].data(), &r, withJac ? ja : nullptr,
                            slots[i].data(), values.data()), "shared evaluation");
                    check(rows[i].evaluate(params[i].data(), &ref, withJac ? jb : nullptr),
                            "independent evaluation");
                    check(r == ref && a[0] == b[0] && a[1] == b[1],
                          "same residuals and derivatives with reversal and parallel branches");
                }
            }
        }
    }
    {
        // Rebuilds must classify the effective branch after timestep changes and
        // temporary fallback overrides. Caching the type on the edge is unsafe.
        Network n(2);
        n.indices[1] = -1;
        n.density = {1.2, 1.2};
        auto edge = n.add(0, 1);
        auto& ep = n.graph[edge];
        auto evaluate = [&](double expected, double derivative, int columns) {
            ProblemBuilder problem;
            problem.addFlowBalance({0}, true, n.graph, n.indices, n.incident, &n.density, n.pressures);
            const auto& row = problem.view().residuals.at(0);
            check(static_cast<int>(row.parameters.size()) == columns, "dependencies follow current flow law");
            double r = 0., slope = 0.;
            double* jac[] = {&slope};
            check(row.evaluate(row.parameters.data(), &r, jac), "rebuilt balance evaluates");
            near(r, expected, 1e-12, "rebuilt balance selects current flow law");
            if (columns) near(slope, derivative, 1e-12, "rebuilt derivative");
        };
        const double gap = -.002 * std::sqrt(.1);
        const double slope = -.001 / std::sqrt(.1);
        evaluate(gap, slope, 1);
        {
            ventilation::EdgeMutationGuard guard(n.graph);
            guard.convertToFixedFlow(edge, .04);
            evaluate(-.04, 0.0, 0);
            guard.convertToFixedFlow(edge, .05);
            evaluate(-.05, 0.0, 0);
        }
        evaluate(gap, slope, 1);
        ep.enabled = {false, true};
        ep.updateForTimestep(0);
        evaluate(0.0, 0.0, 0);
        ep.updateForTimestep(1);
        evaluate(gap, slope, 1);
        ep.type = "fan";
        ep.q_max = .5; ep.q1 = .3; ep.p1 = 50; ep.p_max = 100;
        evaluate(-.5, 0.0, 1);
        ep.has_prescribed_vol = true; ep.current_vol = .06;
        evaluate(-.06, 0.0, 0);
        ep.current_enabled = false;
        evaluate(0.0, 0.0, 0); // disabled takes precedence over prescribed flow
        ep.current_enabled = true; ep.has_prescribed_vol = false;
        ep.vol = {.07}; ep.updateForTimestep(0);
        ep.current_enabled = true;
        evaluate(-.07, 0.0, 0); // legacy C++ vol-only fixed branch
        ep.vol.clear(); ep.type = "unrecognized";
        evaluate(0.0, 0.0, 1); // existing direct-C++ unknown-type behavior
    }
    {
        Network n(7);
        n.add(0,1); n.add(0,1); n.add(1,2); n.add(2,3);
        n.add(1,4, true);
        auto disabled = n.add(1,5); n.graph[disabled].current_enabled = false;
        n.indices[3] = -1;  // fixed pressure boundary
        checkResidual(n, {1}, true);
        checkResidual(n, {1,2}, false);
        n.indices[2] = 1;   // aggregate: two vertices share one scalar unknown
        checkResidual(n, {1}, true);
        checkResidual(n, {1,2}, false);
        // A boundary whose endpoints alias must contribute flow but zero d/dp.
        n.indices[3] = 1;
        checkResidual(n, {1,2}, false);
    }
    {
        Network n(2); n.add(0,1,true);
        ProblemBuilder problem;
        problem.addFlowBalance({0}, true, n.graph, n.indices, n.incident, &n.density, n.pressures);
        check(problem.view().parameters.empty(), "fixed-flow row has no pressure dependency");
        double r = 0.;
        check(problem.view().residuals.at(0).evaluate(nullptr, &r, nullptr), "constant balance evaluates");
        near(r, -.03, 1e-15, "unbalanced fixed flow retained");
    }
    for (int count : {17, 64, 256}) {
        Network n(count);
        for (int i=1; i<count; ++i) n.add(i-1,i);
        ProblemBuilder builder;
        for (int i=0; i<count; ++i)
            builder.addFlowBalance({static_cast<Vertex>(i)}, true, n.graph, n.indices,
                                   n.incident, &n.density, n.pressures);
        const auto& problem = builder.view();
        check(static_cast<int>(problem.residuals.size()) == count &&
              static_cast<int>(problem.parameters.size()) == count, "chain dimensions");
        int entries = 0;
        for (const auto& row : problem.residuals) {
            entries += static_cast<int>(row.parameters.size());
            double r = 0., j[3]{};
            double* jac[] = {j, j+1, j+2};
            check(row.parameters.size() <= 3 && row.evaluate(row.parameters.data(), &r, jac),
                  "chain Jacobian evaluates");
        }
        check(entries == 3*count-2,
            "chain Jacobian storage grows linearly, not quadratically");
    }
    return failures == 0 ? 0 : 1;
}
