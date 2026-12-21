"""Generate the same known-root gap networks as validation PR #678."""
from datetime import datetime,timedelta
from pathlib import Path
import sys
import numpy as np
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


dest=Path(sys.argv[1]); dest.mkdir(parents=True,exist_ok=True)
for count in (8,22,64,128):
    for spread in (0,2,4,6):
        for seed in range(4):
            raw,expected,design,names=make_case(count,spread,seed)
            edges=[(u,v,branch["a"],branch["n"]) for (u,v,_,q),branch
                   in zip(design,raw["ventilation_branches"]) if branch.get("type")=="gap"]
            with (dest/f"{count}-{spread}-{seed}.txt").open("w") as f:
                print(count,len(edges),len(expected),file=f)
                for edge in edges: print(*edge,file=f)
                print(*[r["p"] for r in raw["nodes"][1:count+1]],file=f)
                for row in expected: print(*row,file=f)
