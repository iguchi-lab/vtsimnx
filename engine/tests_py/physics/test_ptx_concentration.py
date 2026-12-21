"""Passive concentration after PTX: exact two-room transport and independent PTX balances."""
import math

import numpy as np
import pytest

from .conftest import requires_solver
from .helpers import read_series
from .test_dry_coupling_default import _check_non_hvac

pytestmark = [pytest.mark.physics, requires_solver]


@pytest.mark.parametrize("dt", [60, 3600])
@pytest.mark.parametrize("balance", ["mass", "volume"])
@pytest.mark.parametrize("basis", ["per_volume", "mixing_ratio"])
def test_passive_concentration_ptx(solver_workdir, monkeypatch, dt, balance, basis):
    _check_non_hvac(solver_workdir, monkeypatch, dt, balance, humidity=True,
                    enthalpy=True, moist_trial="newton_moist_coupled",
                    concentration_basis=basis)


def check_transport(art, out, dt, balance, basis):
    rooms = ("room_a", "room_b")
    edges = (("out_h", "room_a"), ("room_a", "room_b"), ("room_b", "out_l"))
    cs = [read_series(art, out, "concentration_c", r) for r in rooms]
    field = "vent_mass_flow_rate" if basis == "mixing_ratio" and balance == "mass" else "vent_flow_rate"
    flows = [read_series(art, out, field, f"{a}->{b}") for a,b in edges]
    flux = [read_series(art, out, "concentration_flux", f"{a}->{b}") for a,b in edges]
    old = np.array([1100., 900.])
    for k in range(6):
        # Finite volumes: dC/dt = A C + source. A is triangular for either flow
        # direction; integrate its exponential in closed form, including decay.
        A = np.diag([-.0001, 0.])
        source = np.array([0., 3./50.])
        values = {"out_h": 400., "out_l": 600., **{r:cs[i][k] for i,r in enumerate(rooms)}}
        for i,(a,b) in enumerate(edges):
            q = flows[i][k] / (1.2 if field == "vent_mass_flow_rate" else 1.)
            src,dst = (a,b) if q >= 0 else (b,a)
            eta = .2 if i == 0 else 0.
            assert flux[i][k] == pytest.approx(q*(1.-eta)*values[src], abs=.002)
            q = abs(q)
            if src in rooms:
                A[rooms.index(src),rooms.index(src)] -= q/50.
            if dst in rooms:
                row = rooms.index(dst)
                if src in rooms:
                    A[row,rooms.index(src)] += q*(1.-eta)/50.
                else:
                    source[row] += q*(1.-eta)*values[src]/50.
        equilibrium = np.linalg.solve(A, -source)
        a,d = A[0,0],A[1,1]
        ea,ed = math.exp(a*dt),math.exp(d*dt)
        divided = (ea-ed)/(a-d) if abs(a-d) > 1e-12 else dt*ea
        E = np.array([[ea,A[0,1]*divided],[A[1,0]*divided,ed]])
        expected = equilibrium + E @ (old-equilibrium)
        actual = np.array([c[k] for c in cs])
        assert np.all(np.isfinite(actual)) and np.all(actual >= 0.)
        assert actual == pytest.approx(expected, rel=0, abs=.002)
        old = expected
    return cs
