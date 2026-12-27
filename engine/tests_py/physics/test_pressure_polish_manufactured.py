"""A late undamped pressure polish must not spoil a converging damped trajectory."""
from datetime import datetime, timedelta
import numpy as np
import pytest
from .conftest import requires_solver
from .helpers import run_from_raw, read_series_matrix

TOL = 1e-9
HOURS = 12

def gap(dp, a, n):
    # Manufactured pressures differ by >= .25 Pa or exactly zero.
    # The linear transition at near-zero pressure thus does not affect the root.
    return a * np.sign(dp) * abs(dp)**(1.0/n)

def make_case(size, spread, seed):
    rng = np.random.default_rng(seed)
    # The chain guarantees connectedness; half the nodes also connect to an
    # independent boundary or to a random cross edge. No gauge ambiguity.
    expected = rng.integers(-80,81,size=(HOURS//2,size)) / 4.
    expected = np.concatenate((expected, -expected), axis=0)
    pressure = np.column_stack((np.zeros(HOURS), expected, np.zeros((HOURS,2))))
    names = ["outside"] + [f"r{i}" for i in range(size)] + ["supply","exhaust"]
    pairs = {(i,i+1) for i in range(size)}
    for i in range(1,size+1):
        if rng.random() < .35:
            pairs.add((0,i))
        if rng.random() < .5:
            j=int(rng.integers(1,size+1))
            if i!=j:
                pairs.add(tuple(sorted((i,j))))
    design = []
    net = np.zeros_like(pressure)
    branches = []
    for j,(u,v) in enumerate(sorted(pairs)):
        a = float(.003 * 10**(-spread*rng.random()))
        n = float(rng.uniform(1.,2.))
        q = gap(pressure[:,u]-pressure[:,v],a,n)
        key=f"{names[u]}->{names[v]}"
        branches.append(dict(key=key,type="gap",a=a,n=n))
        design.append((u,v,key,q))
        net[:,u]-=q
        net[:,v]+=q
    # Known continuity correction: separate nonnegative inlet and outlet schedules.
    for i in range(1,size+1):
        for u,v,q in ((i,size+2,np.maximum(net[:,i],0.)),
                      (size+1,i,np.maximum(-net[:,i],0.))):
            key=f"{names[u]}->{names[v]}"
            branches.append(dict(key=key,vol=q.tolist()))
            design.append((u,v,key,q))
    start=datetime(2026,1,1)
    raw=dict(simulation=dict(index=dict(start=start.isoformat(),
        end=(start+timedelta(hours=HOURS-1)).isoformat(),timestep=3600,length=HOURS),
        tolerance=dict(ventilation=TOL),calc_flag=dict(p=True,t=False,x=False,c=False),
        ventilation_balance="volume"),
        nodes=[dict(key="outside",p=0.,t=20.,calc_p=False)] +
        [dict(key=x,p=float(rng.uniform(-3,3)),t=20.,v=40.,calc_p=True) for x in names[1:size+1]] +
        [dict(key=x,p=0.,t=20.,calc_p=False) for x in names[-2:]],
        ventilation_branches=branches,thermal_branches=[])
    return raw, expected, design, names


@pytest.mark.physics
@requires_solver
@pytest.mark.parametrize("size,spread,seed", [(128, 0, 1), (64, 0, 3), (128, 0, 3),
    (64, 2, 3), (128, 2, 1), (128, 2, 3), (128, 4, 3)])
def test_pressure_late_polish_keeps_weakly_damped_trajectory(solver_workdir, size, spread, seed):
    # Include previously difficult ordinary solves; require independent\n    # known-root and flow-balance audits as well as zero Ceres dispatch.
    raw, expected, design, names = make_case(size, spread, seed)
    out, art = run_from_raw(raw_config=raw, run_id="pressure_late_polish_manufactured",
                            tmp_base_dir=solver_workdir, add_surface=False,
                            add_capacity=False, add_moisture_capacity=False)
    pk,pv=read_series_matrix(art,out,"vent_pressure")
    qk,qv=read_series_matrix(art,out,"vent_flow_rate")
    pressure=np.asarray(pv,dtype=float)[:,[pk.index(x) for x in names[1:-2]]]
    q=np.asarray(qv,dtype=float)
    assert pressure.shape==expected.shape and len(q)==HOURS
    assert np.isfinite(pressure).all() and np.isfinite(q).all()
    assert float(np.max(abs(pressure-expected))) < 1e-4
    balance=np.zeros((HOURS,len(names)))
    rounding=np.zeros_like(balance)
    for u,v,key,target in design:
        actual=q[:,qk.index(key)]
        ulp=np.abs(np.spacing(actual.astype(np.float32))).astype(float)
        balance[:,u]-=actual
        balance[:,v]+=actual
        rounding[:,u]+=ulp
        rounding[:,v]+=ulp
        assert np.max(abs(actual-target)) < 1e-7
    assert np.all(abs(balance[:,1:-2]) <= TOL+rounding[:,1:-2])
    assert out["metrics"]["pressure_solver"] == "native"
