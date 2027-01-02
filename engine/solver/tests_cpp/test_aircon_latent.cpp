// 空調の潜熱・湿度: コイル除湿、飽和制約
#include "aircon_test_support.h"
#include "aircon/aircon_latent.h"
#include "aircon/aircon_humidity_control.h"
#include "core/humidity/reduced_coil_water.h"
#include "archenv/include/archenv.h"

using namespace aircon_test;

namespace {

void testHumidityBlockSolve() {
    core::humidity::HumiditySolverContext ctx;
    Eigen::MatrixXd a(5,5);
    a << 0., 3., 0., 0., 0.,
         2., 0., 1., 0., 0.,
         0., 0., 0., 5., 0.,
         0., 0., 4., 0., 1.,
         0., 1., 0., 0., 6.;
    ctx.matrix = a.sparseView();
    ctx.solver = std::make_unique<Eigen::SparseLU<Eigen::SparseMatrix<double>>>();
    ctx.solver->compute(ctx.matrix);
    ctx.factorized = ctx.solver->info() == Eigen::Success;
    expectTrue(ctx.factorized, "permuted water matrix");
    Eigen::MatrixXd forcing = Eigen::MatrixXd::Zero(5,11), response;
    for (int col = 0; col < 11; col += 2)
        forcing(col % 5, col) = 1. / (col + 1);
    const Eigen::MatrixXd expected = ctx.solver->solve(forcing);
    expectTrue(ctx.solveSensitivity(forcing,response,1e-12) && response == expected,
               "batched permutations match independent RHS including zero columns");
}

void testHumidityTrialCache() {
    using namespace core::humidity;
    for (bool probe : {false, true}) {
        HumidityNetwork network;
        auto& ctx = probe ? network.humidistatSolverContext() : network.humiditySolverContext();
        Graph graph;
        const Vertex room = graph.addVertex(), ac = graph.addVertex();
        graph[room].type = "normal"; graph[room].v = 50.; graph[room].calc_x = true;
        graph[ac].type = "aircon";
        HumidityNetworkTerms terms;
        terms.updateVertices = {room, ac};
        terms.ventNeighbors = {{ac}, {room}};
        terms.moistureLinks.resize(2);
        double mass = .24;
        auto flow = [&] {
            terms.outSum = {mass, mass};
            terms.inflow = {{{ac, mass}}, {{room, mass}}};
        };
        auto initialize = [](HumiditySolverContext& c) {
            c.xN = c.xIterate = c.xSolved = {.012, .008};
        };
        auto solve = [&](HumiditySolverContext& c, const std::unordered_map<Vertex, double>* fixed = nullptr) {
            initialize(c);
            return solveHumidityImplicitStep(graph, terms, 3600., 1e-10, c, fixed);
        };
        flow();
        const auto first = solve(ctx);
        expectTrue(first.converged && first.patternAnalyzes == 1 && first.factorizes == 1, "initial humidity factor");
        Eigen::MatrixXd forcing = Eigen::MatrixXd::Zero(2,4), response;
        expectTrue(ctx.solveSensitivity(forcing,response,1e-10) && response.isZero(0.),
                   "zero humidity forcing has zero response");
        forcing(0,1) = 1e-18;
        forcing(1,3) = -1.;
        const Eigen::MatrixXd full = ctx.solver->solve(forcing);
        expectTrue(ctx.solveSensitivity(forcing,response,1e-10) && response == full &&
                   response.col(1).norm()>0., "preserve tiny and interleaved humidity columns");
        network.invalidateTrialValues();
        expectTrue(ctx.analyzed && !ctx.factorized && ctx.solution.size() == 0, "rollback keeps symbolic analysis only");
        expectTrue(!ctx.solveSensitivity(forcing,response,1e-10), "discarded factors cannot supply derivatives");
        mass = .12;
        flow();
        const auto second = solve(ctx);
        HumiditySolverContext fresh;
        const auto reference = solve(fresh);
        expectTrue(second.converged && reference.converged && second.patternAnalyzes == 0 &&
                   second.factorizes == 1 && second.solutionReuse == 0, "new values refactorize without analyzing");
        expectNear(ctx.xSolved[room], fresh.xSolved[room], 1e-14, "humidity matches fresh numerical solve");
        expectNear(ctx.xSolved[ac], fresh.xSolved[ac], 1e-14, "mixing matches fresh numerical solve");
        network.invalidateTrialValues();
        const std::unordered_map<Vertex, double> fixed{{ac, .009}};
        const auto changed = solve(ctx, &fixed);
        expectTrue(changed.converged && changed.patternAnalyzes == 1 && changed.factorizes == 1,
                   "different prescribed humidity pattern must reanalyze");
        expectNear(ctx.xSolved[ac], .009, 1e-14, "prescribed boundary after rollback");
        // Changing a prescribed value changes b, not the water matrix.
        const std::unordered_map<Vertex, double> shifted{{ac, .010}};
        const auto rhsOnly = solve(ctx, &shifted);
        expectTrue(rhsOnly.converged && rhsOnly.rhsOnlySolves == 1 && rhsOnly.factorizes == 0,
                   "prescribed value reuses the numerical factors");
        expectNear(ctx.xSolved[ac], .010, 1e-14, "changed prescribed humidity");
        const auto repeated = solve(ctx, &shifted);
        expectTrue(repeated.converged && repeated.solutionReuse == 1, "same water system reuses the solution");
        // Alternate exact row order and membership, without changing graph size.
        for (const auto& rows : {std::vector<Vertex>{ac,room}, {room}, {room,ac}, {room,ac}}) {
            terms.updateVertices=rows;
            const auto result=solve(ctx);
            HumiditySolverContext freshRows;
            expectTrue(result.converged && solve(freshRows).converged, "changed humidity row set solves");
            for (Vertex v : {room,ac}) {
                const auto it=std::find(rows.begin(),rows.end(),v);
                const int expected=it==rows.end() ? -1 : static_cast<int>(it-rows.begin());
                expectTrue(ctx.rowIndex(v)==expected, "old row indices cannot survive membership/order changes");
                if (expected>=0) expectNear(ctx.xSolved[v],freshRows.xSolved[v],1e-14,"fresh row order result");
            }
        }
        network.invalidateCaches();
        expectTrue(!ctx.analyzed && !ctx.factorized && ctx.rowIndex(room)<0,
                   "full invalidation still discards symbolic analysis and row IDs");
    }
}


// Use the actual common water matrix and coil law. Independently
// bisect the scalar water/coil intersection using its two-node balance.
void testCoilWaterResponseAndRoot() {
    using namespace core::humidity;
    const double mass = .24, capacity = 60., xn = .018;
    for (double dt : {60., 300.}) for (bool dry : {false,true}) {
        Graph graph;
        const Vertex room = graph.addVertex(), ac = graph.addVertex();
        graph[room].type="normal"; graph[room].v=50.; graph[room].calc_x=true;
        graph[ac].type="aircon"; graph[ac].on=true;
        graph[ac].current_mode=AirconRequestedMode::Cooling;
        HumidityNetworkTerms terms;
        terms.outSum={mass,mass};
        terms.inflow={{{ac,mass}},{{room,mass}}};
        terms.ventNeighbors={{ac},{room}};
        terms.moistureLinks.resize(2);
        terms.updateVertices={room};
        if (dry) terms.updateVertices.push_back(ac);
        HumiditySolverContext ctx;
        ctx.xN={xn,xn}; ctx.xIterate=ctx.xSolved={xn,dry ? xn : .012};
        const auto stats=solveHumidityImplicitStep(graph,terms,dt,1e-10,ctx);
        expectTrue(stats.converged,"common water response starts with a valid solve");
        if (!stats.converged) continue;
        bool backsolve=false;
        // At a warm outlet both starts give a dry coil. Only the retained
        // fixed boundary needs a response and a rebuild.
        graph[room].key=graph[ac].in_node="return";
        graph[room].current_t=30.;
        graph[ac].current_t=29.;
        graph[ac].ac_spec={{"latent_method","rh95"}};
        SimulationConstants constants{};
        constants.timestep=dt;
        const auto release=coolingCoilBoundary(graph,terms,constants,ctx,ac,backsolve);
        expectTrue(backsolve==!dry && release.has_value()==!dry,"release only a retained wet boundary");
        if (release) {
            expectNear(release->removal,0.,0.,"dry coil releases the drain");
            expectNear(release->supply,xn,1e-12,"dry equilibrium restores initial inventory");
        }
        if (!dry && dt==300.) {
            // Fixed return X = 0.01473 is dry at 22 C, but the mixing
            // equilibrium X = 0.018 would condense. Keep the wet row.
            graph[ac].current_t=22.;
            const auto wet=coolingCoilBoundary(graph,terms,constants,ctx,ac,backsolve);
            expectTrue(wet && wet->removal>0.,"renewed condensation keeps a wet boundary");
            if (wet) expectNear(wet->supply,archenv::absolute_humidity(22.,95.),1e-12,
                                "wet equilibrium follows the RH95 supply law");
        }
        const auto response=coilWaterResponse(graph,terms,ctx,ac,room,constants,backsolve);
        expectTrue(backsolve && response.has_value(),"one common water backsolve");
        if (!response) continue;
        const double gain=mass/(capacity/dt+mass);
        expectNear(response->gain,gain,1e-12,"affine independent room response");
        const double s0=ctx.xSolved[ac], x0=ctx.xSolved[room];
        expectNear(x0,(capacity/dt*xn+mass*s0)/(capacity/dt+mass),1e-12,
                   "physical room water balance before coil root");
        for (const std::string method : {"rh95","bf","coil_aoaf"}) for (bool moist : {false,true}) {
            graph[ac].ac_spec={{"latent_method",method},{"bf",.2},{"Af",.133},{"Ao",4.84}};
            AirconValidationData data{};
            data.indoorTemp=30.; data.airconTemp=12.;
            auto coil=[&](double x, CoilPartials* d=nullptr) {
                data.indoorX=x;
                return aircon::latent::estimateLatentProcess(data,OperationMode::Cooling,
                        mass*archenv::SPECIFIC_HEAT_AIR*18.,.2,graph[ac],moist,d);
            };
            double lo=0., hi=xn;
            for (int j=0;j<70;++j) {
                const double s=(lo+hi)/2.;
                const double x=(capacity/dt*xn+mass*s)/(capacity/dt+mass);
                if (coil(x).supplyX>s) lo=s; else hi=s;
            }
            const double ref=(lo+hi)/2.;
            const auto first=coil(x0);
            const auto root=coilWaterEquilibrium(ac,12.,s0,x0,response->gain,first,coil,
                                              [](double){return true;});
            expectTrue(root.has_value(),"wet scalar intersection: "+method);
            if (!root) continue;
            expectNear(root->supply,ref,2e-12,"shared coil root vs independent bisection");
            const double returnX=(capacity/dt*xn+mass*root->supply)/(capacity/dt+mass);
            expectNear(root->removal,mass*(returnX-root->supply),1e-12,"root conserves water");
            const auto rejected=coilWaterEquilibrium(ac,12.,s0,x0,response->gain,first,coil,
                                                  [](double){return false;});
            expectTrue(!rejected,"network acceptance may reject a valid scalar root");
        }
    }
}

// Differentiate the physical wet constraint through the same sparse
// mixing factors. Check all derivative columns against independently
// bisected scalar roots, including the initial moisture inventory.
void testReducedCoilSensitivity() {
    using namespace core::humidity;
    const double mass=.24, capacity=60.;
    for (double dt : {60.,300.,3600.}) for (const std::string method : {"rh95","bf","coil_aoaf"})
        for (double xn : {.004,.018}) {
            Graph graph;
            const Vertex room=graph.addVertex(), ac=graph.addVertex();
            graph[room].type="normal"; graph[room].v=50.; graph[room].calc_x=true;
            auto& coil=graph[ac];
            coil.type="aircon"; coil.on=true; coil.current_mode=AirconRequestedMode::Cooling;
            coil.ac_spec={{"latent_method",method},{"bf",.2},{"Af",.133},{"Ao",4.84}};
            HumidityNetworkTerms terms;
            terms.outSum={mass,mass}; terms.inflow={{{ac,mass}},{{room,mass}}};
            terms.ventNeighbors={{ac},{room}}; terms.moistureLinks.resize(2);
            terms.updateVertices={room,ac};
            HumiditySolverContext ctx;
            ctx.xN=ctx.xIterate=ctx.xSolved={xn,xn};
            const auto stats=solveHumidityImplicitStep(graph,terms,dt,1e-10,ctx);
            expectTrue(stats.converged,"dry mixing matrix before reduction");
            if (!stats.converged) continue;
            auto humidity=ctx.xSolved;
            const auto reduced=reduceCoolingFleet(graph,ctx,{{ac,room,30.,12.,mass,0,1,true}},1e-10,humidity);
            expectTrue(reduced.has_value(),"reduced cooling water root: "+method);
            if (!reduced) continue;
            const auto root=[&](double ti,double to,double initial,double circulation) {
                const auto returnX=[&](double s){return (capacity/dt*initial+circulation*s)/(capacity/dt+circulation);};
                double lo=0.,hi=initial;
                for (int j=0;j<70;++j) {
                    const double s=(lo+hi)/2.;
                    if (aircon::latent::evaluateCoolingCoil(coil,ti,to,returnX(s),circulation).supplyX>s) lo=s; else hi=s;
                }
                const double supply=(lo+hi)/2.;
                return Eigen::Vector2d{returnX(supply),supply};
            };
            const auto ref=root(30.,12.,xn,mass);
            expectNear(humidity[room],ref[0],2e-12,"reduced return water");
            expectNear(humidity[ac],ref[1],2e-12,"reduced supply water");
            expectNear(reduced->loads[0].condensationRateKgPerS,mass*(ref[0]-ref[1]),1e-12,"reduced drain");
            Eigen::MatrixXd sensitivity=Eigen::MatrixXd::Zero(2,4);
            // The dry recirculation solution is X_room=X_coil=X_n.
            sensitivity.col(2).setOnes();
            // Differentiate A(m)X=b-d at the wet, accepted state.
            Eigen::VectorXd massRhs=Eigen::VectorXd::Zero(2);
            massRhs[ctx.rowAt(room)]=-dt/capacity*(humidity[room]-humidity[ac]);
            massRhs[ctx.rowAt(ac)]=humidity[room]-humidity[ac];
            sensitivity.col(3)=ctx.solver->solve(massRhs);
            Eigen::MatrixXd dm=Eigen::MatrixXd::Zero(1,4);
            dm(0,3)=1.;
            Eigen::MatrixXd fixedT=sensitivity.rightCols(2);
            const Eigen::MatrixXd fixedMass=dm.rightCols(2);
            expectTrue(applyReducedFleetSensitivity(*reduced,ctx,fixedT,&fixedMass,true),
                       "fixed-temperature water derivative");
            expectTrue(applyReducedFleetSensitivity(*reduced,ctx,sensitivity,&dm),
                       "finite implicit moisture derivative");
            expectTrue(fixedT == sensitivity.rightCols(2),
                       "density correction agrees with the full humidity and mass columns");
            const double ht=1e-4,hx=1e-7;
            Eigen::Matrix<double,2,4> fd;
            fd.col(0)=(root(30.+ht,12.,xn,mass)-root(30.-ht,12.,xn,mass))/(2*ht);
            fd.col(1)=(root(30.,12.+ht,xn,mass)-root(30.,12.-ht,xn,mass))/(2*ht);
            fd.col(2)=(root(30.,12.,xn+hx,mass)-root(30.,12.,xn-hx,mass))/(2*hx);
            fd.col(3)=(root(30.,12.,xn,mass+ht)-root(30.,12.,xn,mass-ht))/(2*ht);
            expectTrue((sensitivity-fd).cwiseAbs().maxCoeff()<2e-6,"wet differentiation vs independent root");
        }
}

// At equality the outlet follows the dry side. On the other side,
// differentiate *within* the wet branch, past the dry-coil roundoff band.
void testOneSidedCoilPartials() {
    using namespace aircon::latent;
    constexpr double ti = 30., to = 18., m = 0.24, dx = 1e-7;
    for (const std::string method : {"rh95", "bf", "rh100", "none", "ideal_coil"}) {
        VertexProperties ac{};
        ac.control_mode = AirconControlMode::TemperaturePriority;
        ac.ac_spec = {{"latent_method", method}, {"bf", .2}, {"bf_flow_correction", false}};
        const double onset = method == "bf" ? archenv::absolute_humidity(15., 100.) :
            method == "rh95" ? archenv::absolute_humidity(to, 95.) : saturationHumidityUpperBound(to);
        const auto supply = [&](double x, CoilPartials* d = nullptr) {
            return evaluateCoolingCoil(ac, ti, to, x, m, true, d).supplyX;
        };
        CoilPartials dry, wet;
        const double x0 = supply(onset, &dry);
        const double x1 = supply(onset + dx, &wet);
        expectNear(x0, onset, 0., method + " equality passes water through");
        expectNear(dry.dInX, (x0 - supply(onset - dx)) / dx, 1e-9, method + " dry side");
        expectNear(dry.dOutT, 0., 0., method + " dry side temperature");
        expectTrue(x1 < onset + dx, method + " wet side removes water");
        expectNear(wet.dInX, (supply(onset + 2*dx) - x1) / dx, 1e-9, method + " wet side");
        expectNear(wet.dInX, method == "bf" ? .2 : 0., 1e-12, method + " wet inlet fraction");
    }
}

// RH95 at near-saturation inlet must not impose finite latent duty at
// vanishing sensible lift. Check the forward model and its Newton tangent.
void testRh95ZeroLiftContinuity() {
    using namespace aircon::latent;
    VertexProperties ac{};
    ac.control_mode=AirconControlMode::TemperaturePriority;
    ac.ac_spec={{"latent_method","rh95"}};
    constexpr double ti=27., m=.24, h=1e-5;
    const double xi=archenv::absolute_humidity(ti,97.);
    for (bool moist : {false,true}) {
        const auto eval=[&](double a,double b,double x,CoilPartials* d=nullptr) {
            return evaluateCoolingCoil(ac,a,b,x,m,moist,d);
        };
        const auto zero=eval(ti,ti,xi);
        expectNear(zero.supplyX,xi,0.,"RH95 zero sensible lift is passthrough");
        expectNear(zero.latentHeatCapacity,0.,0.,"RH95 zero sensible lift has no latent duty");
        const auto near=eval(ti,ti-h,xi);
        expectTrue(near.condensationRateKgPerS>0. && near.latentHeatCapacity<.1,
                   "RH95 wet duty vanishes continuously");
        const double to=ti-.02;
        CoilPartials d;
        const auto wet=eval(ti,to,xi,&d);
        expectNear(wet.supplyX,xi-(archenv::absolute_humidity(ti,100.)-
                                  archenv::absolute_humidity(to,100.)),1e-12,
                   "RH95 water removal is bounded by the saturated cooling path");
        expectNear(d.dInT,(eval(ti+h,to,xi).supplyX-eval(ti-h,to,xi).supplyX)/(2*h),1e-8,
                   "RH95 inlet temperature tangent");
        expectNear(d.dOutT,(eval(ti,to+h,xi).supplyX-eval(ti,to-h,xi).supplyX)/(2*h),1e-8,
                   "RH95 outlet temperature tangent");
        expectNear(d.dInX,(eval(ti,to,xi+1e-7).supplyX-eval(ti,to,xi-1e-7).supplyX)/2e-7,1e-8,
                   "RH95 inlet humidity tangent");
        expectNear(eval(ti,18.,archenv::absolute_humidity(ti,90.)).supplyX,
                   archenv::absolute_humidity(18.,95.),1e-12,"ordinary RH95 target is unchanged");
    }
}

// Ao/Af has two distinct switches: onset at the surface dew point
// and the change of the mean humidity law at X_in = X_sat(T_e).
void testAoafHumiditySwitches() {
    using namespace aircon::latent;
    VertexProperties ac{};
    ac.control_mode = AirconControlMode::TemperaturePriority;
    ac.ac_spec = {{"latent_method", "coil_aoaf"}, {"Af", .133}, {"Ao", 4.84}};
    constexpr double ti = 30., to = 18., m = .24, h = 1e-7;
    const auto coil = [&](double x, CoilPartials* partials = nullptr) {
        return evaluateCoolingCoil(ac, ti, to, x, m, true, partials);
    };
    double lo = 0., hi = archenv::absolute_humidity(to, 100.);
    for (int i = 0; i < 55; ++i) {
        const double x = (lo + hi) / 2.;
        if (x > coil(x).coilX) hi = x;
        else lo = x;
    }
    const double onset = lo;
    const double meanSwitch = archenv::absolute_humidity(to, 100.);
    expectTrue(coil(onset - h).condensationRateKgPerS == 0. &&
               coil(onset + h).condensationRateKgPerS > 0., "Ao/Af straddles the dry/wet switch");
    for (double boundary : {onset, meanSwitch}) {
        for (double sign : {-1., 1.}) {
            CoilPartials d;
            const double x = boundary + sign * h;
            const auto center = coil(x, &d);
            const double fd = (coil(x + h/2).supplyX - coil(x - h/2).supplyX) / h;
            expectTrue(!center.saturationLimited, "test the coil, not the outlet cap");
            expectNear(d.dInX, fd, 2e-6, "Ao/Af derivative on each side of humidity switch");
        }
    }
}

void testCoolingFloorUsesCoilOnly() {
    using namespace aircon::latent;
    AirconValidationData data{};
    data.indoorTemp = 30.;
    data.indoorX = .017;
    data.additionalSupplyXUpperBound = .001;
    constexpr double flow = .2;
    for (const std::string method : {"bf", "coil_aoaf", "literature", "rh95", "ideal_coil"}) {
        VertexProperties ac{};
        ac.control_mode = AirconControlMode::HumidityPriority;
        ac.ac_spec = {{"latent_method", method}, {"bf", .2}, {"Af", .133}, {"Ao", 4.84}};
        ac.min_coil_temperature = 8.;
        const double outlet = minimumCoolingOutletTemperature(data, ac, flow, true);
        const auto coil = evaluateCoolingCoil(ac, data.indoorTemp, outlet, data.indoorX,
                                               flow * archenv::DENSITY_DRY_AIR, true);
        expectNear(coil.coilTemp, ac.min_coil_temperature, 1e-8, method + " temperature floor");
        expectNear(coolingCapacityAtFloor(data, ac, flow, true), totalHeatCapacity(coil), 1e-8,
                   method + " floor ignores downstream humidity limit");
        ac.control_mode = AirconControlMode::TemperatureHumidity;
        ac.aircon_step.humidity_supply_request = .003;
        const double expected = thermal_moist_air::processedEnthalpyHeatW(
            data.indoorTemp, data.indoorX, ac.min_coil_temperature,
            saturationHumidityUpperBound(ac.min_coil_temperature), flow, false);
        expectNear(coolingCapacityAtFloor(data, ac, flow, true), expected, 1e-8,
                   method + " simultaneous floor excludes reheat");
        expectTrue(ac.ac_spec["latent_method"] == method &&
                   ac.control_mode == AirconControlMode::TemperatureHumidity, "read-only trial");
    }
}

// Check the enthalpy chain rule against direct differencing of the
// complete forward equipment law (not of the analytic heat partials).
void testCoilEnthalpyPartials() {
    using namespace core::humidity;
    constexpr double ti=30.,to=12.,mass=.24;
    for (const std::string method : {"rh95","bf","coil_aoaf","rh100","none","ideal_coil"})
        for (double x : {.004,.010,.018}) {
            VertexProperties ac{};
            ac.control_mode=AirconControlMode::TemperaturePriority;
            ac.ac_spec={{"latent_method",method},{"bf",.2},{"bf_reference_flow_rate",.24},{"Af",.133},{"Ao",4.84}};
            const auto trial=evaluateCoolingCapacityTrial(ac,ti,to,x,mass,true);
            expectTrue(trial.has_value(),method+" capacity linearization");
            const auto& heat=trial.value().heat;
            const auto total=[&](double a,double b,double c,double m) {
                return aircon::latent::totalHeatCapacity(aircon::latent::evaluateCoolingCoil(ac,a,b,c,m));
            };
            auto check=[&](double actual,double reference,const std::string& name) {
                expectNear(actual,reference,1e-3+2e-5*std::abs(reference),method+" capacity "+name);
            };
            constexpr double ht=1e-4,hx=1e-7,hm=1e-5;
            check(heat.dInT,(total(ti+ht,to,x,mass)-total(ti-ht,to,x,mass))/(2*ht),"Tin");
            check(heat.dOutT,(total(ti,to+ht,x,mass)-total(ti,to-ht,x,mass))/(2*ht),"Tout");
            check(heat.dInX,(total(ti,to,x+hx,mass)-total(ti,to,x-hx,mass))/(2*hx),"Xin");
            check(heat.dMass,(total(ti,to,x,mass+hm)-total(ti,to,x,mass-hm))/(2*hm),"mass");
            if (aircon::latent::usesPhysicalCoil(ac)) {
                const auto surface=[&](double a,double b,double c,double m) {
                    return aircon::latent::evaluateCoolingCoil(ac,a,b,c,m).coilTemp;
                };
                const auto& d=trial.value().loads.surfacePartials;
                check(d.dInT,(surface(ti+ht,to,x,mass)-surface(ti-ht,to,x,mass))/(2*ht),"surface Tin");
                check(d.dOutT,(surface(ti,to+ht,x,mass)-surface(ti,to-ht,x,mass))/(2*ht),"surface Tout");
                check(d.dInX,(surface(ti,to,x+hx,mass)-surface(ti,to,x-hx,mass))/(2*hx),"surface Xin");
                check(d.dMass,(surface(ti,to,x,mass+hm)-surface(ti,to,x,mass-hm))/(2*hm),"surface mass");
            }
        }
    // Heating conserves humidity. Its total duty varies with inlet X
    // through moist-air heat capacity, but no water is removed.
    constexpr double x=.008;
    const auto heat=coilEnthalpyPartials(20.,35.,x,x,mass,CoilPartials{},true);
    const auto total=[&](double a,double b,double c,double m) {
        const double eqFlow=m/archenv::DENSITY_DRY_AIR;
        return thermal_moist_air::processedEnthalpyHeatW(a,c,b,c,eqFlow,true);
    };
    constexpr double h=1e-5,hx=1e-7;
    expectNear(heat.dInT,(total(20.+h,35.,x,mass)-total(20.-h,35.,x,mass))/(2*h),1e-4,"heating Tin");
    expectNear(heat.dOutT,(total(20.,35.+h,x,mass)-total(20.,35.-h,x,mass))/(2*h),1e-4,"heating Tout");
    expectNear(heat.dInX,(total(20.,35.,x+hx,mass)-total(20.,35.,x-hx,mass))/(2*hx),1e-3,"heating Xin");
    expectNear(heat.dMass,(total(20.,35.,x,mass+h)-total(20.,35.,x,mass-h))/(2*h),1e-4,"heating mass");
    const auto off=coilEnthalpyPartials(ti,to,x,x,0.,CoilPartials{});
    expectNear(off.dInT,0.,0.,"zero flow capacity partial");
    expectNear(off.dMass,0.,0.,"zero flow mass partial");
}

// Compare all four supply derivatives for fixed request, dry and
// saturated endpoints, and an interior gross-capacity-limited reheat.
void testReheatPartials() {
    using namespace aircon::latent;
    struct Case {double to, xi, request, rating; bool limited;};
    for (bool moist : {false,true})
        for (const Case a : {Case{27.,.016,.008,20.,false}, Case{10.,.016,.015,20.,false},
                             Case{27.,.004,.008,20.,false}, Case{27.,.016,.008,4.5,true}}) {
        VertexProperties ac{};
        ac.type="aircon"; ac.model="RAC"; ac.control_mode=AirconControlMode::TemperatureHumidity;
        ac.aircon_step.humidity_supply_request=a.request;
        ac.min_coil_temperature=5.;
        ac.ac_spec={{"Q",{{"cooling",{{"max",a.rating}}}}}};
        ac.initializeAirconSpec();
        constexpr double ti=30., m=.24, ht=1e-4,hx=1e-7,hm=1e-5;
        CoilPartials d;
        const auto base=evaluateCoolingCoil(ac,ti,a.to,a.xi,m,moist,&d);
        expectTrue(base.humidityCapacityLimited==a.limited,"reheat test regime");
        auto supply=[&](double t,double to,double x,double m) {
            return evaluateCoolingCoil(ac,t,to,x,m,moist).supplyX;
        };
        auto check=[&](double actual,double numeric,const char* name) {
            expectNear(actual,numeric,1e-8+2e-5*std::abs(numeric),name);
        };
        check(d.dInT,(supply(ti+ht,a.to,a.xi,m)-supply(ti-ht,a.to,a.xi,m))/(2*ht),"reheat Tin");
        check(d.dOutT,(supply(ti,a.to+ht,a.xi,m)-supply(ti,a.to-ht,a.xi,m))/(2*ht),"reheat Tout");
        check(d.dInX,(supply(ti,a.to,a.xi+hx,m)-supply(ti,a.to,a.xi-hx,m))/(2*hx),"reheat Xin");
        check(d.dMass,(supply(ti,a.to,a.xi,m+hm)-supply(ti,a.to,a.xi,m-hm))/(2*hm),"reheat mass");
    }
}

// Compare coupled equipment rows against an independently iterated
// full water balance, not another use of the reduced fleet algorithm.
void testReducedCoolingFleetWater() {
    using namespace core::humidity;
    constexpr double mass=.18,mix=.02,cap=60.;
    for (int n : {2,4}) for (double dt : {60.,3600.})
        for (const std::string method : {"rh95","bf","coil_aoaf"})
            for (bool mixed : {false,true}) {
        Graph graph;
        for (int i=0;i<2*n;++i) graph.addVertex();
        HumidityNetworkTerms terms;
        terms.outSum.resize(2*n);
        terms.inflow.resize(2*n);
        terms.ventNeighbors.resize(2*n);
        terms.moistureLinks.resize(2*n);
        std::vector<CoolingWaterUnit> units;
        Eigen::VectorXd initial(n), inlet(n), outlet(n);
        HumiditySolverContext ctx;
        ctx.xN.resize(2*n);
        for (int k=0;k<n;++k) {
            const Vertex room=k, ac=n+k, previous=(k+n-1)%n, next=(k+1)%n;
            auto& r=graph[room];
            r.type="normal"; r.calc_x=true; r.v=50.;
            auto& a=graph[ac];
            a.type="aircon"; a.on=true; a.current_mode=AirconRequestedMode::Cooling;
            a.ac_spec={{"latent_method",method},{"bf",.2},{"Af",.133},{"Ao",4.84}};
            terms.outSum[room]=mass+mix;
            terms.outSum[ac]=mass;
            terms.inflow[room]={{ac,mass},{previous,mix}};
            terms.inflow[ac]={{room,mass}};
            terms.ventNeighbors[room]={ac,previous};
            if (next!=previous) terms.ventNeighbors[room].push_back(next);
            terms.ventNeighbors[ac]={room};
            initial[k]=mixed && k%2 ? .004 : .018;
            inlet[k]=30.;
            outlet[k]=mixed && k%2 ? 26. : 12.;
            ctx.xN[room]=ctx.xN[ac]=initial[k];
            units.push_back({ac,room,inlet[k],outlet[k],mass,k,n+k});
            terms.updateVertices.push_back(room);
            terms.updateVertices.push_back(ac);
        }
        ctx.xIterate=ctx.xSolved=ctx.xN;
        const auto stats=solveHumidityImplicitStep(graph,terms,dt,1e-10,ctx);
        expectTrue(stats.converged,"fleet dry matrix");
        if (!stats.converged) continue;
        auto humidity=ctx.xSolved;
        const auto fleet=reduceCoolingFleet(graph,ctx,units,1e-10,humidity);
        expectTrue(fleet.has_value(),"fleet wet/dry reduced water: "+method);
        if (!fleet) continue;
        // Iterate the independent physical room ledger with its two
        // incoming advective terms; no sparse response or coil Jacobian.
        const auto reference=[&](const Eigen::VectorXd& ti,const Eigen::VectorXd& to,const Eigen::VectorXd& xn) {
            Eigen::VectorXd room=xn, supply(n), next(n);
            for (int iter=0;iter<12000;++iter) {
                for (int k=0;k<n;++k)
                    supply[k]=aircon::latent::evaluateCoolingCoil(graph[n+k],ti[k],to[k],room[k],mass).supplyX;
                for (int k=0;k<n;++k)
                    next[k]=(cap/dt*xn[k]+mass*supply[k]+mix*room[(k+n-1)%n])/(cap/dt+mass+mix);
                double error=(next-room).cwiseAbs().maxCoeff();
                room=next;
                if (error<1e-15) break;
            }
            Eigen::VectorXd answer(2*n);
            for (int k=0;k<n;++k) {
                answer[ctx.rowAt(static_cast<Vertex>(k))]=room[k];
                answer[ctx.rowAt(static_cast<Vertex>(n+k))]=
                    aircon::latent::evaluateCoolingCoil(graph[n+k],ti[k],to[k],room[k],mass).supplyX;
            }
            return answer;
        };
        const auto ref=reference(inlet,outlet,initial);
        for (int k=0;k<n;++k) {
            const auto r=static_cast<Vertex>(k), a=static_cast<Vertex>(n+k);
            expectNear(humidity[r],ref[ctx.rowAt(r)],2e-12,"fleet independently balanced return");
            expectNear(humidity[a],ref[ctx.rowAt(a)],2e-12,"fleet independently balanced supply");
            expectNear(fleet->loads[k].condensationRateKgPerS,mass*(humidity[r]-humidity[a]),1e-12,"fleet water drain");
        }
        Eigen::MatrixXd rhs=Eigen::MatrixXd::Zero(2*n,3*n);
        for (int k=0;k<n;++k) rhs(ctx.rowAt(static_cast<Vertex>(k)),2*n+k)=1.;
        Eigen::MatrixXd sensitivity=ctx.solver->solve(rhs);
        expectTrue(applyReducedFleetSensitivity(*fleet,ctx,sensitivity),"fleet implicit derivatives");
        Eigen::MatrixXd fd(2*n,3*n);
        for (int k=0;k<3*n;++k) {
            auto it=inlet,ot=outlet,xn=initial;
            const double h=k<2*n ? 1e-4 : 1e-7;
            Eigen::VectorXd* value=k<n ? &it : (k<2*n ? &ot : &xn);
            (*value)[k%n]+=h;
            const auto plus=reference(it,ot,xn);
            (*value)[k%n]-=2*h;
            fd.col(k)=(plus-reference(it,ot,xn))/(2*h);
        }
        expectTrue((sensitivity-fd).cwiseAbs().maxCoeff()<3e-6,"fleet derivative vs independent full water iteration");
    }
}

// Issue #24: locate the actual dry/wet transition without duplicating its formula.
void testReportAoAfReferenceValues() {
    // Committee report pp.44-45, steps 4-8, evaluated independently in SI.
    // Current coupled inlet is deliberately used, per the requested scope.
    for (const std::string method : {"coil_aoaf", "aoaf", "literature"}) {
        VertexProperties node{};
        node.control_mode = AirconControlMode::TemperaturePriority;
        node.ac_spec = {{"latent_method", method}, {"Af", 0.133}, {"Ao", 4.84}};
        AirconValidationData data{};
        data.indoorTemp = 28.0;
        data.airconTemp = 16.0;
        data.indoorX = 0.014;
        const auto wet = aircon::latent::estimateLatentProcess(
            data, OperationMode::Cooling, 3621.6, 0.25, node, false);
        expectNear(wet.coilTemp, 13.649849836623403, 1e-8, "report step 7 coil temperature");
        expectNear(wet.latentHeatCapacity, 3132.6478214188082, 1e-5,
            "report step 8 latent watts (unconstrained outlet)");
        data.indoorX = 0.004;
        const auto dry = aircon::latent::estimateLatentProcess(
            data, OperationMode::Cooling, 3621.6, 0.25, node, false);
        expectTrue(std::isfinite(dry.coilTemp), "regularized dry coil has finite temperature");
        expectNear(dry.latentHeatCapacity, 0.0, 1e-9, "report dry branch");
    }
}

void testCoilDewPointContinuity() {
    struct CoilCase { double t, sensible, flow, faceArea, surfaceArea; };
    const std::vector<CoilCase> cases = {
        {27.5, 4725.0, 0.3, 0.133, 4.84},
        {30.0, 3000.0, 0.2, 0.133, 4.84},
        {24.0, 1500.0, 0.15, 0.133, 4.84},
        {27.5, 4725.0, 0.3, 0.2, 6.0},
    };
    for (const auto& c : cases) {
        for (const std::string method : {"coil_aoaf", "aoaf", "literature"}) {
            for (const bool moist : {false, true}) {
                VertexProperties node{};
                node.current_pre_rh = std::numeric_limits<double>::quiet_NaN();
                node.ac_spec = {{"latent_method", method}, {"Af", c.faceArea}, {"Ao", c.surfaceArea}};
                AirconValidationData data{};
                data.indoorTemp = c.t;
                data.airconTemp = c.t - c.sensible /
                    (archenv::SPECIFIC_HEAT_AIR * archenv::DENSITY_DRY_AIR * c.flow);
                auto evaluate = [&](double x) {
                    data.indoorX = x;
                    return aircon::latent::estimateLatentProcess(
                        data, OperationMode::Cooling, c.sensible, c.flow, node, moist);
                };
                const double wetX = archenv::absolute_humidity(c.t, 100.0);
                expectNear(evaluate(0.0).latentHeatCapacity, 0.0, 1e-10, "dry air has no latent load");
                expectTrue(evaluate(wetX).latentHeatCapacity > 1.0, "wet side of coil onset exists");
                double low = 0.0, high = wetX;
                for (int i = 0; i < 60; ++i) {
                    const double mid = 0.5 * (low + high);
                    if (evaluate(mid).latentHeatCapacity > 1e-9) high = mid;
                    else low = mid;
                }
                constexpr double epsilonX = 1e-8;
                const auto below = evaluate(low - epsilonX);
                const auto above = evaluate(high + epsilonX);
                expectNear(below.latentHeatCapacity, 0.0, 1e-7, "below dew boundary stays dry");
                expectTrue(above.latentHeatCapacity > 0.0 && above.latentHeatCapacity < 0.1,
                           "latent load must start continuously at zero: " + method +
                           " above_W=" + std::to_string(above.latentHeatCapacity));
                expectTrue(std::abs(above.supplyX - below.supplyX) < 1e-7,
                           "supply humidity must be continuous across dew boundary");
                const double saturationX = archenv::absolute_humidity(data.airconTemp, 100.0);
                expectTrue(std::abs(evaluate(saturationX + epsilonX).latentHeatCapacity -
                                    evaluate(saturationX - epsilonX).latentHeatCapacity) < 0.1,
                           "latent load stays continuous across outlet saturation limit");
                double previousLoad = 0.0;
                for (int i = 0; i <= 64; ++i) {
                    const double x = wetX * i / 64.0;
                    const auto result = evaluate(x);
                    expectTrue(std::isfinite(result.latentHeatCapacity) && result.latentHeatCapacity >= 0.0,
                               "coil latent load is finite and nonnegative");
                    expectTrue(result.latentHeatCapacity + 1e-7 >= previousLoad,
                               "coil latent load increases with inlet humidity");
                    expectTrue(result.supplyX >= 0.0 && result.supplyX <= x,
                               "cooling coil cannot create water or return negative humidity");
                    expectNear(result.condensationRateKgPerS,
                               archenv::DENSITY_DRY_AIR * c.flow * (x - result.supplyX), 1e-12,
                               "condensate matches air-side water removal");
                    previousLoad = result.latentHeatCapacity;
                }
                if (method == "coil_aoaf" && !moist) {
                    std::cout << "coil onset: T=" << c.t << " sensible_W=" << c.sensible
                              << " x=" << high << " latent_just_above_W=" << above.latentHeatCapacity << "\n";
                }
            }
        }
    }
}

void testPassiveDischargeWaterBalance() {
    for (const std::string variant : {"parallel_reverse", "disabled", "storage", "source",
                                     "mixing", "conduction", "controlled_room"}) {
        ThermalNetwork net;
        auto ac = makeNode("AC", "aircon", 15.0);
        ac.in_node = "return";
        ac.set_node = variant == "controlled_room" ? "outlet" : "room";
        net.addNode(ac);
        auto outlet = makeNode("outlet", "normal", 15.0);
        outlet.calc_x = true;
        outlet.v = variant == "storage" ? 1.0 : 0.0;
        net.addNode(outlet);
        net.addNode(makeNode("room", "normal", 27.0));
        auto edge = [&](const std::string& key, const std::string& source,
                        const std::string& target, double flow, bool enabled = true,
                        double generation = 0.0, const std::string& type = "advection") {
            EdgeProperties e{};
            e.key = e.unique_id = key;
            e.source = source;
            e.target = target;
            e.type = type;
            e.flow_rate = flow;
            e.current_enabled = enabled;
            e.current_humidity_generation = generation;
            net.addEdge(e);
        };
        edge("in1", "AC", "outlet", 0.1);
        edge("in2", "outlet", "AC", -0.2);
        edge("out1", "outlet", "room", 0.1);
        edge("out2", "room", "outlet", -0.2 + 3e-6);
        if (variant == "source") edge("gen", "room", "outlet", 0.0, true, 1e-6);
        if (variant == "mixing") edge("mix", "room", "outlet", 1e-6);
        if (variant == "conduction") edge("heat", "room", "outlet", 0.0, true, 0.0, "conductance");
        if (variant == "disabled") edge("ignored", "room", "outlet", 1.0, false, 1.0);
        const auto constraints = aircon::network_utils::supplyOutlets(net, ac);
        if (variant != "parallel_reverse" && variant != "disabled") {
            if (variant == "storage" || variant == "controlled_room")
                expectTrue(constraints.empty(), variant + ": not a discharge plenum");
            else
                expectTrue(constraints.size() == 1 && !constraints.front().supplyXUpperBound,
                           variant + ": check saturation without a pure-supply constraint");
            continue;
        }
        expectTrue(constraints.size() == 1, variant + ": one discharge constraint");
        if (constraints.empty()) continue;
        expectTrue(constraints.front().supplyXUpperBound.has_value(), "passive outlet must limit humidity");
        const double upper = constraints.front().supplyXUpperBound.value_or(0.);
        const double outletLimit = aircon::latent::saturationHumidityUpperBound(15.);
        const double sat = archenv::absolute_humidity(15.0, 100.0);
        expectNear(upper / outletLimit, 1.0 - 1e-5, 1e-12,
                   "parallel and reversed flows preserve the plenum water balance");
        expectTrue(upper * 0.3 / (0.3 - 3e-6) < sat,
                   "water-conserving outlet stays below saturation");

        if (variant == "disabled") {
            auto& g = net.getGraph();
            const auto check = [&](bool pure, const char* what) {
                const auto outlets = aircon::network_utils::supplyOutlets(net, ac);
                expectTrue(outlets.size() == 1 && outlets.front().supplyXUpperBound.has_value() == pure, what);
            };
            for (auto e : g.edges()) {
                if (g[e].key != "ignored") continue;
                auto& branch = g[e];
                branch.current_enabled = true;
                branch.current_humidity_generation = 0.;
                check(false, "enabled reverse inlet mixes into outlet");
                branch.flow_rate = -0.1;
                check(true, "flow reversal restores the passive outlet");
                branch.moisture_conductance = 0.01;
                check(false, "diffusion prevents a passive supply bound");
                branch.current_enabled = false;
            }
            edge("added", "outlet", "room", 0., true, 0., "conductance");
            check(false, "new non-advective edge invalidates the incident list");
            for (auto e : g.edges())
                if (g[e].key == "added") g[e].current_enabled = false;
            check(true, "disabled heat edge has no effect on the supply bound");
        }

        // Annual ideal_rh60_1 stopped at August 11 02:00 with an outlet
        // 4.9e-17 kg/kg above the guarded target, still below saturation.
        // A linear solve need not reproduce an upstream bound bit for bit.
        auto inlet = makeNode("return", "normal", 30.0);
        inlet.current_x = 0.020;
        net.addNode(inlet);
        auto& supply = net.getNode("AC");
        supply.on = true;
        supply.outside_node = "return";
        supply.ac_spec = {{"latent_method", "none"}};
        supply.current_x = upper;
        auto& discharge = net.getNode("outlet");
        discharge.current_x = outletLimit + 5e-17;
        TestController controller;
        int calls = 0;
        std::vector<CallRecord> history;
        controller.registerModelForTesting("AC", std::make_unique<FakeAirconModel>(&calls, &history));
        FlowRateMap flows;
        flows[{"return", "AC"}] = 0.3;
        std::ostringstream logs;
        expectTrue(controller.checkAcceptedState(net, flows, 1e-9, logs),
                   "sub-saturated discharge must not stall on a roundoff-sized target overshoot");
        aircon::latent::LatentProcessResult boundary;
        boundary.supplyXUpperBound = upper;
        boundary.supplyX = upper;
        boundary.condensationRateKgPerS = 1e-4;
        supply.aircon_moisture_removal_kg_s = boundary.condensationRateKgPerS;
        supply.current_x = upper + 5e-17;
        const double acceptedX = supply.current_x;
        expectTrue(!aircon::latent::supplyHumidityNeedsUpdate(supply, boundary, 1e-9),
                   "sub-saturated AC also distinguishes guarded target from physical acceptance");
        expectTrue(!aircon::latent::applySupplyHumidityToAirconNode(net, "AC", boundary, 1e-9),
                   "tiny safe target drift cannot consume the boundary iteration budget");
        expectNear(supply.current_x, acceptedX, 0,
                   "within-tolerance acceptance never silently changes the solved water state");
        discharge.current_x = sat * (1.0 + 1e-7);
        expectTrue(aircon::latent::applySupplyHumidityToAirconNode(net, "AC", boundary, 1e-9),
                   "supersaturated plenum still forces the upstream boundary to be reapplied");
        expectTrue(!controller.checkAcceptedState(net, flows, 1e-9, logs),
                   "true discharge supersaturation is rejected");
        discharge.current_x = std::numeric_limits<double>::quiet_NaN();
        expectTrue(!controller.checkAcceptedState(net, flows, 1e-9, logs),
                   "non-finite discharge humidity is rejected");
    }
}

void testMixedDischargeSaturationAcceptance() {
    ThermalNetwork net;
    auto ac = makeNode("AC", "aircon", 5.03);
    ac.on = true; ac.in_node = "return"; ac.set_node = "room"; ac.outside_node = "return";
    ac.ac_spec = {{"latent_method", "none"}};
    ac.current_x = aircon::latent::saturationHumidityUpperBound(ac.current_t);
    net.addNode(ac);
    auto inlet = makeNode("return", "normal", 28.0);
    inlet.current_x = 0.018; net.addNode(inlet);
    net.addNode(makeNode("room", "normal", 26.0));
    auto outlet = makeNode("outlet", "normal", 7.38104);
    outlet.calc_x = true; outlet.v = 0.0;
    outlet.current_x = 0.00641686; // Annual reverse-flow mixture: RH about 100.68%.
    net.addNode(outlet);
    auto edge = [&](const std::string& key, const std::string& from,
                    const std::string& to, double q) {
        EdgeProperties e{};
        e.key = e.unique_id = key; e.source = from; e.target = to;
        e.type = "advection"; e.flow_rate = q; e.current_enabled = true;
        net.addEdge(e);
    };
    edge("supply", "AC", "outlet", 0.045);
    edge("reverse", "outlet", "return", -0.005);
    edge("discharge", "outlet", "room", 0.050);
    const auto outlets = aircon::network_utils::supplyOutlets(net, ac);
    expectTrue(outlets.size() == 1 && !outlets.front().supplyXUpperBound,
               "mixed outlet needs a saturation check but must not cap the coil");
    TestController controller;
    controller.registerModelForTesting("AC", std::make_unique<FakeAirconModel>(nullptr, nullptr));
    FlowRateMap flows;
    flows[{"return", "AC"}] = 0.045;
    std::ostringstream logs;
    expectTrue(!controller.invalidCoolingOutlet(net, flows).empty(),
               "a mixed supersaturated operating point is unavailable without plenum condensation");
    expectTrue(!controller.checkAcceptedState(net, flows, 1e-7, logs),
               "common acceptance includes the actual mixed outlet");
    expectNear(net.getNode("outlet").current_x, outlet.current_x, 0.0,
               "checking a mixed outlet must not silently delete water");
    net.getNode("outlet").current_x = aircon::latent::saturationHumidityUpperBound(outlet.current_t);
    expectTrue(controller.invalidCoolingOutlet(net, flows).empty(),
               "unsaturated reverse-flow mixing remains admissible");
    auto& unit = net.getNode("AC");
    unit.current_mode = AirconRequestedMode::Cooling;
    unit.control_mode = AirconControlMode::HumidityPriority;
    unit.current_pre_rh = 60.0;
    unit.current_t = inlet.current_t + 5.0;
    expectTrue(!controller.invalidCoolingOutlet(net, flows).empty(),
               "a cooling-only humidistat cannot accept a heating coil");
}

void testSettledFanTrialAdvancesToDehumidification() {
    ThermalNetwork thermal;
    VentilationNetwork ventilation;
    auto room = makeNode("ROOM", "normal", 26.2392);
    room.current_x = archenv::absolute_humidity(room.current_t, 63.33);
    thermal.addNode(room);
    auto inlet = makeNode("RETURN", "normal", 27.0);
    inlet.current_x = 0.014;
    thermal.addNode(inlet);
    auto ac = makeNode("AC", "aircon", 26.9993);
    ac.on = true; ac.in_node = ac.outside_node = "RETURN"; ac.set_node = "ROOM";
    ac.current_x = inlet.current_x;
    ac.control_mode = AirconControlMode::HumidityPriority; ac.current_pre_rh = 60.0;
    ac.current_requested_pre_temp = 27.0; ac.current_pre_temp = room.current_t;
    ac.aircon_control_state = AirconControlState::SetpointControlled;
    ac.aircon_step.humidity_overcool_hold = ac.aircon_step.humidity_demand = true;
    ac.aircon_step.humidity_supply_request = 0.006;
    ac.aircon_step.humidity_search = {26.23919, 26.239204, -0.001, 0.001};
    ac.ac_spec = {{"latent_method", "none"}, {"Q", {{"cooling", {{"rtd", 7.2}}}}}};
    ac.initializeAirconSpec();
    thermal.addNode(ac);
    TestController controller;
    controller.registerModelForTesting("AC", std::make_unique<FakeAirconModel>(nullptr, nullptr));
    FlowRateMap flows;
    flows[{"RETURN", "AC"}] = 0.045;
    SimulationConstants constants{};
    constants.humidityCalc = true;
    std::ostringstream logs;
    expectTrue(controller.checkAndAdjustCapacity(thermal, ventilation, constants, flows, logs),
               "settled fan-only root cannot be accepted while humidity is still demanded");
    expectNear(thermal.getNode("AC").current_pre_temp, room.current_t, 0.0,
               "phase transition first requests re-evaluation at the same temperature");
    const auto& bracket = thermal.getNode("AC").aircon_step.humidity_search;
    expectNear(bracket.low, ac.current_requested_pre_temp - ac.max_overcooling, 0.,
               "humidity phase starts at the physical floor");
    expectNear(bracket.high, room.current_t, 0., "fan-only solution bounds the humidity phase");
    expectTrue(!std::isfinite(bracket.errorLow) && !std::isfinite(bracket.errorHigh),
               "fan-only errors cannot drive the humidity interpolation");
    expectTrue(controller.checkAndAdjustCapacity(thermal, ventilation, constants, flows, logs),
               "the next evaluation starts the dehumidification root");
    expectTrue(thermal.getNode("AC").current_pre_temp < room.current_t-0.1,
               "humidity request lowers the effective temperature after fan-only evaluation");
}

} // namespace

// 吸込とほぼ同じ吹出（丸め差）は乾きコイル: 除湿 0 で通過扱いにする。
// 微小な正の除湿が残ると吹出湿度が固定境界のままになり、能力上限で
// 吹出=吸込を外側反復で追い続けて収束しなかった（標準住宅＋湿度制御の年間計算）。
void testNearlyDryCoilIsExactPassthrough() {
    VertexProperties node{};
    node.control_mode = AirconControlMode::TemperatureHumidity;
    node.min_coil_temperature = 5.0;
    AirconValidationData data{};
    data.indoorTemp = 30.3;
    data.airconTemp = 20.6;
    data.indoorX = 0.0149883;
    for (const double gap : {1e-12, 5e-11}) {
        node.aircon_step.humidity_supply_request = data.indoorX - gap;
        const auto r = aircon::latent::estimateLatentProcess(
            data, OperationMode::Cooling, 3000.0, 0.2777777778, node, false);
        expectTrue(r.supplyX == data.indoorX, "sub-tolerance dehumidification snaps to the inlet");
        expectTrue(r.condensationRateKgPerS == 0.0, "dry coil removes no water");
    }
    node.aircon_step.humidity_supply_request = data.indoorX - 1e-6;
    const auto wet = aircon::latent::estimateLatentProcess(
        data, OperationMode::Cooling, 3000.0, 0.2777777778, node, false);
    expectTrue(wet.condensationRateKgPerS > 0.0, "a real request still dehumidifies");
}

// 温湿度同時制御でも、目標絶対湿度は要求設定温度ではなく実室温で換算する（#156）。
void testHumidityTargetUsesRoomTemperature() {
    VertexProperties ac{};
    ac.control_mode = AirconControlMode::TemperatureHumidity;
    ac.current_requested_pre_temp = 26.0;
    ac.current_pre_temp = 26.0;
    ac.current_pre_rh = 60.0;
    const double hot = aircon::humidity_control::targetHumidityRatio(ac, 30.3);
    expectNear(hot, archenv::absolute_humidity(30.3, 60.0), 1e-15, "target at the actual room temperature");
    expectTrue(hot > archenv::absolute_humidity(26.0, 60.0), "a hotter room tolerates more moisture at the same RH");
    // 30.3 °C・x=0.015 は RH 約 55 % なので、能力不足の時刻でも除湿要求にならない。
    expectTrue(0.015 < hot, "no dehumidification demand below the RH setpoint");
}

// Independent BF mixing and Ao/Af transfer calculations, 0.1 m3/s dry-air basis.
static void checkCoilReference(const char* law, double surface, double outletX) {
    VertexProperties u{};
    u.control_mode = AirconControlMode::HumidityPriority;
    u.ac_spec = {{"latent_method", law}, {"Ao", 2.}, {"Af", .133},
                 {"bf_reference_flow_rate", .45755416666666665}, {"bf", .1}};
    const auto wet = aircon::latent::evaluateCoolingCoil(u, 27., 16., .013, .12, true);
    expectNear(wet.coilTemp, surface, 1e-7, "wet surface temperature");
    expectNear(wet.supplyX, outletX, 1e-11, "wet supply humidity");
    expectNear(wet.condensationRateKgPerS, .12 * (.013 - outletX), 1e-11, "water removal");
    const auto dry = aircon::latent::evaluateCoolingCoil(u, 27., 16., .006, .12, true);
    expectTrue(dry.supplyX == .006 && dry.condensationRateKgPerS == 0., "dry coil");
}

int main() {
    checkCoilReference("bf", 15.9997076773, .0113576574656);
    checkCoilReference("coil_aoaf", 9.35339022053, .0085785351451);
    testCoilWaterResponseAndRoot();
    testReducedCoilSensitivity();
    testCoilEnthalpyPartials();
    testReheatPartials();
    testOneSidedCoilPartials();
    testRh95ZeroLiftContinuity();
    testAoafHumiditySwitches();
    testCoolingFloorUsesCoilOnly();
    testHumidityBlockSolve();
    testHumidityTrialCache();
    testReducedCoolingFleetWater();
    testNearlyDryCoilIsExactPassthrough();
    testHumidityTargetUsesRoomTemperature();
    testMixedDischargeSaturationAcceptance();
    testSettledFanTrialAdvancesToDehumidification();
    // Reference BF varies with actual network airflow, without changing that flow.
    {
        VertexProperties node{};
        node.ac_spec = {{"latent_method", "bf"}, {"bf_reference_flow_rate", 0.4}};
        expectNear(aircon::latent::effectiveBypassFactor(node, 0.4), 0.1, 1e-12,
                   "reference airflow uses default reference BF 0.1");
        expectNear(aircon::latent::effectiveBypassFactor(node, 0.2), 0.01, 1e-12,
                   "half reference airflow improves contact");
        expectNear(aircon::latent::effectiveBypassFactor(node, 0.8), std::sqrt(0.1), 1e-12,
                   "double reference airflow increases bypass");
        node.ac_spec["V_inner"] = {{"cooling", {{"rtd", 0.8}}}};
        expectNear(aircon::latent::effectiveBypassFactor(node, 0.4), 0.1, 1e-12,
                   "explicit reference overrides catalog rating");
        node.ac_spec.erase("bf_reference_flow_rate");
        expectNear(aircon::latent::effectiveBypassFactor(node, 0.4), 0.01, 1e-12,
                   "catalog rated cooling airflow supplies the reference");
        node.ac_spec["bf_flow_correction"] = false;
        expectNear(aircon::latent::effectiveBypassFactor(node, 0.4), 0.1, 1e-12,
                   "fixed-BF compatibility is explicit");
    }
    // BF is a single-surface contact model. The restored report Ao/Af model
    // uses arithmetic-mean driving states, so these BF identities do not apply.
    for (const std::string method : {"bf"}) {
        for (const double flow : {0.003, 0.015, 0.05, 0.2510001063, 0.8}) {
            for (const double xin : {0.004, 0.01082139648, 0.020}) {
                VertexProperties node{};
                node.control_mode = AirconControlMode::TemperaturePriority;
                node.ac_spec = {{"latent_method", method}, {"Af", 0.133}, {"Ao", 4.84},
                               {"bf_reference_flow_rate", 0.4575541667}};
                AirconValidationData data{};
                data.indoorTemp = 28.38200378;
                data.airconTemp = 15.71959877;
                data.indoorX = xin;
                const double sensible = archenv::DENSITY_DRY_AIR * flow *
                    archenv::SPECIFIC_HEAT_AIR * (data.indoorTemp-data.airconTemp);
                for (bool moist : {false, true}) {
                    const auto result = aircon::latent::estimateLatentProcess(
                        data, OperationMode::Cooling, sensible, flow, node, moist);
                    expectTrue(std::isfinite(result.coilTemp) && result.coilTemp <= data.airconTemp,
                               "cooling surface cannot be warmer than outlet: " + method);
                    expectTrue(result.supplyX >= std::min(xin, result.coilX) - 1e-7,
                               "outlet cannot cross the wet-surface humidity: " + method);
                    expectTrue(result.supplyX <= xin && result.supplyX >= 0.0,
                               "no humidification or negative water: " + method);
                    expectNear(result.condensationRateKgPerS,
                        archenv::DENSITY_DRY_AIR * flow * (xin-result.supplyX), 1e-12,
                        "condensate uses actual network airflow, including below 400 m3/h");
                    const double bf = result.effectiveBypassFactor;
                    expectNear(bf*data.indoorTemp+(1-bf)*result.coilTemp,
                               data.airconTemp, 1e-9, "single surface reproduces sensible outlet");
                }
            }
        }
    }
    // A default migration must preserve explicit values, including zero and aliases.
    {
        AirconValidationData data{};
        data.indoorTemp = 28.0;
        data.airconTemp = 16.0;
        data.indoorX = 0.012;
        constexpr double flow = 0.25;
        const double sensible = archenv::DENSITY_DRY_AIR * flow *
            archenv::SPECIFIC_HEAT_AIR * (data.indoorTemp - data.airconTemp);
        auto evaluate = [&](const nlohmann::json& spec) {
            VertexProperties node{};
            node.control_mode = AirconControlMode::TemperaturePriority;
            node.ac_spec = spec;
            return aircon::latent::estimateLatentProcess(
                data, OperationMode::Cooling, sensible, flow, node, false);
        };
        const auto implicit = evaluate({{"latent_method", "bf"}});
        const auto explicitDefault = evaluate({{"latent_method", "bf"}, {"bf", 0.1}});
        const auto previousDefault = evaluate({{"latent_method", "bf"}, {"bf", 0.2}});
        expectNear(implicit.supplyX, explicitDefault.supplyX, 1e-12,
                   "omitted BF uses 0.1");
        expectNear(implicit.coilTemp, explicitDefault.coilTemp, 1e-12,
                   "default BF uses the same coil state as explicit 0.1");
        expectTrue(previousDefault.latentHeatCapacity > implicit.latentHeatCapacity + 1.0,
                   "explicit old BF=0.2 remains distinct from the new default");
        for (const char* alias : {"bf", "BF", "bypass_factor"}) {
            for (const double value : {0.0, 0.1, 0.2}) {
                const auto actual = evaluate({{"latent_method", "bf"}, {alias, value}});
                const auto canonical = evaluate({{"latent_method", "bf"}, {"bf", value}});
                expectNear(actual.supplyX, canonical.supplyX, 1e-12,
                           std::string("explicit BF alias is preserved: ") + alias);
            }
        }
        const auto zero = evaluate({{"latent_method", "bf"}, {"bf", 0.0}});
        expectNear(zero.coilTemp, data.airconTemp, 1e-12,
                   "BF=0 is an explicit value, not a missing default");
    }
    testPassiveDischargeWaterBalance();
    {
        const double t = 25.0000009;
        const double x = std::nextafter(archenv::absolute_humidity(t, 100.0), 0.0);
        expectTrue(x < archenv::absolute_humidity(t, 100.0),
                   "serialization fixture is unsaturated in double precision");
        expectTrue(static_cast<double>(static_cast<float>(x)) >
                       archenv::absolute_humidity(static_cast<float>(t), 100.0),
                   "serialization fixture becomes supersaturated in f32 artifacts");
        expectTrue(!aircon::latent::unsaturatedBeforeAndAfterSerialization(t, x),
                   "artifact-only supersaturation is rejected without an RH tolerance");
        expectTrue(aircon::latent::unsaturatedBeforeAndAfterSerialization(
                       t, aircon::latent::saturationHumidityUpperBound(t)),
                   "guarded boundary survives artifact rounding");
    }
    expectNear(archenv::saturation_vapor_pressure(100.0), 101324.6, 1e-7,
               "saturation reference matches Python report conversion");
    expectNear(archenv::saturation_vapor_pressure(-20.0), 103.15, 0.1,
               "saturation over ice at -20 C (Goff-Gratch)");
    testReportAoAfReferenceValues();
    testCoilDewPointContinuity();
    TwoAirconFixture fixture;
    auto& thermal = fixture.thermal;
    auto& controller = fixture.controller;

    // OFF/heating humidity belongs to the implicit mixing equation. Controller
    // updates must not overwrite a solved value with a stale inlet snapshot.
    {
        auto& b = thermal.getNode("B");
        auto& in = thermal.getNode("IN");
        b.on = false;
        b.current_mode = AirconRequestedMode::Off;
        b.in_node = "IN";
        b.current_x = 0.008;
        b.aircon_moisture_removal_kg_s = 0.001;
        in.current_x = 0.020;
        bool supplyChanged = false;
        (void)controller.controlAllAircons(thermal, 0.5, std::cout, &supplyChanged, 1e-9);
        expectTrue(humiditySolveNode(b), "OFF is an algebraic humidity unknown");
        expectTrue(!supplyChanged, "OFF does not write a fixed humidity boundary");
        expectNear(b.current_x, 0.008, 0.0, "control preserves the current solved humidity");
        expectNear(b.aircon_moisture_removal_kg_s, 0.0, 0.0, "OFF clears condensation");
        b.on = true;
        b.current_mode = AirconRequestedMode::Heating;
        controller.syncHumidityBoundariesBeforeSolve(thermal);
        expectTrue(humiditySolveNode(b), "heating is an algebraic humidity unknown");
        expectNear(b.current_x, 0.008, 0.0, "pre-solve sync does not copy stale inlet humidity");
        b.current_mode = AirconRequestedMode::Cooling;
        b.ac_spec = nlohmann::json{{"latent_method", "coil_aoaf"}};
        expectTrue(humiditySolveNode(b), "inactive cooling is a mixing unknown");
        aircon::latent::LatentProcessResult loads{};
        loads.supplyX = b.current_x - 5e-5;
        loads.condensationRateKgPerS = 1e-6;
        expectTrue(aircon::latent::applySupplyHumidityToAirconNode(thermal, "B", loads, 1e-9),
                   "a 5e-5 humidity defect cannot be hidden by a tolerance floor");
        const double acceptedX = b.current_x;
        loads.supplyX = acceptedX + 5e-10;
        expectTrue(!aircon::latent::applySupplyHumidityToAirconNode(thermal, "B", loads, 1e-9),
                   "an in-tolerance boundary needs no re-solve");
        expectNear(b.current_x, acceptedX, 0.0, "no re-solve means no boundary mutation");
    }

    // A temperature-only cooler cannot independently remove moisture to meet
    // pre_rh. Check dry/wet operation, zero cooling, and every latent method.
    for (const std::string method : {"rh95", "bf", "coil_aoaf", "none"}) {
        for (bool moist : {false, true}) {
            AirconValidationData vd{};
            vd.indoorTemp = 30.0;
            vd.indoorX = 0.018;
            vd.setTemp = 28.0;
            VertexProperties ac{};
            ac.current_requested_pre_temp = 24.0;
            ac.ac_spec = {{"latent_method", method}};
            for (double outlet : {30.0, 29.999, 29.0, 12.0}) {
                vd.airconTemp = outlet;
                const double sensible = 1.2 * 0.2 * 1005.0 * (vd.indoorTemp - outlet);
                ac.current_pre_rh = std::numeric_limits<double>::quiet_NaN();
                const auto reference = aircon::latent::estimateLatentProcess(
                    vd, OperationMode::Cooling, sensible, 0.2, ac, moist);
                for (double rh : {40.0, 60.0, 80.0}) {
                    ac.current_pre_rh = rh;
                    const auto loads = aircon::latent::estimateLatentProcess(
                        vd, OperationMode::Cooling, sensible, 0.2, ac, moist);
                    expectNear(loads.supplyX, reference.supplyX, 0.0, "RH does not override " + method);
                    expectNear(loads.latentHeatCapacity, reference.latentHeatCapacity, 0.0,
                               "RH does not add independent latent load");
                    expectNear(loads.reheatCapacity, 0.0, 0.0, "temperature priority has no reheat");
                    if (outlet >= 29.0) {
                        expectNear(loads.supplyX, vd.indoorX, 0.0, "dry cooling keeps inlet moisture");
                        expectNear(loads.latentHeatCapacity, 0.0, 1e-8, "dry coil has no latent load");
                    } else {
                        expectTrue(loads.latentHeatCapacity > 0.0 && loads.supplyRhPercent <= 100.0,
                                   "wet cooling removes moisture without supersaturation");
                    }
                }
            }
        }
    }

    // Every model must honor the sensible outlet temperature and derive water
    // and latent energy from the same final (non-supersaturated) state.
    for (const std::string method : {"rh95", "bf", "coil_aoaf", "none", "ideal"}) {
        for (bool moist : {false, true}) {
            AirconValidationData vd{};
            vd.indoorTemp = 30.0;
            vd.indoorX = 0.024;
            vd.airconTemp = 12.0;
            VertexProperties ac{};
            ac.current_requested_pre_temp = 27.0;
            if (method == "ideal") ac.current_pre_rh = 60.0;
            ac.ac_spec = {{"latent_method", method == "ideal" ? "none" : method}};
            const auto loads = aircon::latent::estimateLatentProcess(
                vd, OperationMode::Cooling, 4300.0, 0.2, ac, moist);
            const double mass = archenv::DENSITY_DRY_AIR * 0.2 * (vd.indoorX - loads.supplyX);
            expectTrue(loads.supplyRhPercent <= 100.0 && loads.supplyX >= 0.0,
                       "all cooling methods remain unsaturated: " + method);
            expectNear(loads.condensationRateKgPerS, mass, 1e-12, "condensate balances water");
            if (moist) {
                expectNear(aircon::latent::totalHeatCapacity(loads),
                    thermal_moist_air::processedEnthalpyHeatW(
                        vd.indoorTemp, vd.indoorX, vd.airconTemp, loads.supplyX, 0.2, false),
                    1e-8, "enthalpy uses final outlet humidity");
            } else {
                expectNear(loads.sensibleHeatCapacity, 4300.0, 0.0, "sensible has priority");
                expectNear(loads.latentHeatCapacity, mass * archenv::vapor_latent_heat(12.0),
                           1e-8, "latent energy uses final condensate");
            }
            auto& b = thermal.getNode("B");
            b.on = true;
            b.current_mode = AirconRequestedMode::Cooling;
            b.current_x = loads.supplyXUpperBound + 5e-5;
            expectTrue(aircon::latent::applySupplyHumidityToAirconNode(thermal, "B", loads, 1e-3),
                       "coarse tolerance cannot accept supersaturation");
            expectTrue(b.current_x <= loads.supplyXUpperBound, "boundary applies hard saturation cap");
            b.current_x = loads.supplyX - 1e-5;
            expectTrue(aircon::latent::supplyHumidityNeedsUpdate(b, loads, 1e-3),
                       "coarse tolerance cannot retain a stale supply boundary");
        }
    }

    return finish();
}
