// Included by test_coupled_solver.cpp after the common network fixtures.
// All perturbation sizes are chosen without inspecting the predicted slope.
struct FdStats {
    int count = 0;
    double worst = 0.;
    void compare(double a, double b, const std::string& label, double tol=2.e-7) {
        const double error=std::abs(a-b)/(1.+std::abs(a)+std::abs(b));
        if (!(error<=tol)) {
            std::cerr<<label<<" analytic="<<a<<" numerical="<<b<<" error="<<error<<"\n";
            throw std::runtime_error(label);
        }
        ++count;
        worst=std::max(worst,error);
    }
    void report(const std::string& name) const {
        std::cout<<"branch_fd "<<name<<" entries="<<count<<" worst="<<worst<<"\n";
    }
};

void branchSweep() {
    using Point=std::array<double,7>;
    const Point steps{1.e-5,1.e-5,1.e-4,1.e-4,1.e-7,1.e-7,1.e-6};
    for (const std::string kind : {"simple_opening","gap","pressure_loss","fan","fixed_flow"}) {
        FdStats stats;
        for (int mode=0; mode<5; ++mode) {
            SimulationConstants c{};
            c.ventilationMassBalance=mode!=0;
            c.ventilationMoistDensity=mode>=3;
            c.ventilationOpeningDensityRho0=mode==2 || mode==4;
            ventilation::flow_curve::applySimulationTuning(c);
            auto e=edge(kind,"A","B",.75);
            e.h_to=.4;
            e.q_max_rated=.3; e.q1_rated=.12; e.p_max_rated=90.; e.p1_rated=40.;
            for (double p : {-42.,-21.,-8.,2.,14.,22.}) {
                e.current_vol=p>0. ? .02 : -.02;
                const Point y{p,1.,27.,12.,.015,.005,.82};
                auto flow=[&](const Point& x) {
                    return branchFlow(e,x[0],x[1],x[2],x[3],x[4],x[5],x[6]);
                };
                const auto f=flow(y);
                const Point jac{f.dp,-f.dp,f.ts,f.tt,f.xs,f.xt,f.speed};
                for (size_t j=0;j<y.size();++j) {
                    Point a=y,b=y;
                    a[j]+=steps[j]; b[j]-=steps[j];
                    stats.compare(jac[j],(flow(a).mass-flow(b).mass)/(a[j]-b[j]),
                                  kind+" col="+std::to_string(j));
                }
            }
        }
        stats.report(kind);
    }
}

void materialSweep() {
    FdStats stats;
    for (double x : {.004,.015}) {
        const std::array<double,4> y{x,.009,27.,16.};
        auto watts=[](const auto& u) {
            return .021*(u[0]-u[1])*(2500800.+1846.*(u[0]>u[1]?u[2]:u[3]));
        };
        const auto q=core::humidity::phaseHeat(.021,y[0],y[1],y[2],y[3]);
        const double d[]={q.dAirX,-q.dAirX,q.fromAir?q.dDonorT:0.,q.fromAir?0.:q.dDonorT};
        for (int j=0;j<4;++j) {
            auto a=y,b=y;
            const double h=j<2?1.e-7:1.e-4;
            a[j]+=h; b[j]-=h;
            stats.compare(d[j],(watts(a)-watts(b))/(a[j]-b[j]),"phase heat");
        }
    }
    stats.report("phase");
}

// Eliminate a wall and solve the water balance directly, with no use of
// the solver's assembly, psychrometrics, source or derivative routines.
std::array<double,2> roomResidual(double p, double t, double n, bool wet) {
    const double in=.012, out=1.2*.009*std::pow(p,2./3.);
    const double qs=n*std::clamp(62.+3.6*(24.-t),0.,106.);
    const double wall=(10.*t+20.*14.+.4*qs)/30.;
    const double heat=10.*(t-wall)-37.;
    if (!wet) return {out-in,heat-.6*qs+in*1006.*(t-31.)+1006.*.01*(t-21.)};
    const auto h=[](double T,double x){return 1006.*T+(2500800.+1846.*T)*x;};
    const double vapor=2.e-5, g=(106.*n-qs)/(2500800.+1846.*t);
    const double x=(in*.012+.01*.008+.002*.006+vapor+g)/(out+.01+.002);
    return {out-in,heat-106.*n+.4*qs-vapor*(2500800.+1846.*t)
        +in*(h(t,x)-h(31.,.012))+.01*(h(t,x)-h(21.,.008))};
}

void roomSweep(SimulationConstants c) {
    for (bool wet : {false,true}) {
        c.humidityCalc=c.moistEnthalpyEnabled=c.moistureCouplingEnabled=wet;
        c.temperatureRelaxation=c.humidityRelaxation=1.;
        c.ventilationMassBalance=c.ventilationMoistDensity=false;
        c.latentCouplingMode=0;
        std::vector<VertexProperties> nodes;
        for (std::string k : {"L","A","W","R","C"}) {
            VertexProperties v{};
            v.key=k;
            v.type=k=="W"?"layer":k=="C"?"capacity":"normal";
            v.calc_t=k=="A" || k=="W";
            v.calc_p=k=="A"; v.calc_x=wet && k=="A";
            v.current_t=k=="L"?31.:k=="R"?14.:21.;
            v.current_x=k=="L"?.012:k=="R"?.006:.008;
            if (k=="A") v.v=30.;
            nodes.push_back(v);
        }
        auto supply=edge("fixed_flow","L","A",0.);
        supply.has_prescribed_vol=true;
        supply.current_vol=.01;
        supply.current_humidity_generation=wet?2.e-5:0.;
        const std::vector<EdgeProperties> flows{supply,edge("gap","A","R",0.)};
        std::vector<EdgeProperties> heat{edge("conductance","A","W",0.),
            edge("conductance","W","R",0.),edge("conductance","C","A",0.),
            edge("heat_generation","L","A",0.),edge("conductance","A","R",0.)};
        heat[0].conductance=10.; heat[1].conductance=20.;
        heat[2].conductance=10.06; heat[2].subtype="air_capacity";
        heat[3].current_heat_generation=37.;
        heat[4].conductance=0.; heat[4].moisture_conductance=.002;
        heat[4].moisture_transfer_type="vapor_diffusion";
        if (wet) {
            auto phase=c;
            phase.temperatureCalc=true;
            phase.latentCouplingMode=2;
            auto material=nodes;
            auto links=heat;
            auto& w=material.at(2);
            w.type="normal";
            w.calc_x=true;
            w.moisture_capacity=36.;
            links[0].moisture_transfer_type="phase_change";
            links[0].moisture_conductance=.002;
            for (double x : {.003,.016}) {
                w.current_x=x;
                VentilationNetwork air;
                ThermalNetwork net;
                std::ostringstream log;
                air.buildFromData(material,flows,phase,log);
                net.buildFromData(material,links,flows,phase,log);
                air.getNode("A").current_p=3.;
                std::vector<double> xn(net.getGraph().vertexCount());
                for (auto v:net.getGraph().vertices()) xn[v]=net.getGraph()[v].current_x;
                net.setMoistEnthalpyHumidityXn(xn);
                coupled_solver::test::checkReducedJacobian(air,net,phase);
            }
        }
        VentilationNetwork vent;
        ThermalNetwork thermal;
        std::ostringstream logs;
        vent.buildFromData(nodes,flows,c,logs);
        thermal.buildFromData(nodes,heat,flows,c,logs);
        const auto& keys=thermal.getKeyToVertex();
        const auto room=keys.at("A"), wall=keys.at("W");
        auto& graph=thermal.getGraph();
        std::vector<double> history(graph.vertexCount());
        for (auto v:graph.vertices()) history[v]=graph[v].current_x;
        thermal.setMoistEnthalpyHumidityXn(history);
        const std::vector<double> counts{2.,0.,1.,2.,2.};
        const people::RunScope run({{room,counts,{{room,.6},{wall,.4}},106.,24.,62.,3.6}},wet);
        FdStats stats;
        for (int step=0;step<5;++step) {
            const double t=step==3?8.:step==4?45.:27.;
            graph[room].current_t=vent.getNode("A").current_t=t;
            const people::StepScope active(graph,step);
            for (double p : {3.,6.}) {
                const auto actual=coupled_solver::test::roomLinearization(vent,thermal,c,p,t);
                const auto ref=[&](double dp,double dt){return roomResidual(p+dp,t+dt,counts[step],wet);};
                for (int i=0;i<2;++i) {
                    stats.compare(actual[i],ref(0,0)[i],"room residual",1.e-10);
                    const double h=1.e-4;
                    stats.compare(actual[2+2*i],(ref(h,0)[i]-ref(-h,0)[i])/(2*h),"room pressure");
                    stats.compare(actual[3+2*i],(ref(0,h)[i]-ref(0,-h)[i])/(2*h),"room temperature");
                }
            }
        }
        stats.report(wet?"PTX":"PT");
    }
}
