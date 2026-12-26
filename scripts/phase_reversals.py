"""Check alternating adsorption and desorption on three solver revisions."""
from datetime import datetime, timedelta
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from app.builder import build_config
from tests_py.physics.helpers import read_series


def model(dt, alpha, reverse, mode):
    n = 96
    outdoor = [.005 if (i // 12) % 2 == 0 else .011 for i in range(n)]
    start = datetime(2026, 1, 1)
    end = start + timedelta(seconds=dt * (n - 1))
    sim = dict(index=dict(start=start.isoformat(), end=end.isoformat(), length=n, timestep=dt),
               calc_flag=dict(p=True, t=True, x=True, c=False),
               ventilation_balance="mass",
               tolerance=dict(thermal=1e-7, convergence=1e-7, coupling_humidity=1e-10, ventilation=1e-9),
               coupling=dict(moisture_enabled=True, latent_coupling_mode="from_phase_change",
                             moist_enthalpy_enabled=mode != "sensible", latent_relaxation=alpha,
                             latent_absolute_tolerance_w=1e-7, latent_relative_tolerance=1e-9),
               log=dict(verbosity=0))
    if mode == "moist":
        sim.update(ventilation_density="moist", ventilation_opening_density="upwind")
    config = dict(simulation=sim,
                  nodes=[dict(key="outside", t=20., x=outdoor, p=8.),
                         dict(key="room", t=20., x=.008, calc_t=True, calc_x=True, v=100., p=2., calc_p=True),
                         dict(key="mat", t=20., x=.008, calc_t=True, calc_x=True),
                         dict(key="sink", t=20., x=.008, p=0.)],
                  thermal_branches=[dict(key="outside->room", conductance=10.),
                                    dict(key="outside->mat", conductance=10.),
                                    dict(key="room->mat" if reverse else "mat->room",
                                         conductance=0., moisture_conductance=.002)],
                  ventilation_branches=[dict(key=k, type="simple_opening", alpha=.7, area=.01)
                                        for k in ("outside->room", "room->sink")])
    built = build_config(config, output_path=None, add_surface=False, add_aircon=False,
                         add_capacity=False, add_moisture_capacity=False)
    next(x for x in built["nodes"] if x["key"] == "mat")["moisture_capacity"] = 50.
    return json.dumps(built, allow_nan=False), np.array(outdoor)


def check(exe, data, outdoor, dt, mode):
    with TemporaryDirectory() as d:
        root = Path(d)
        (root / "input.json").write_text(data)
        p = subprocess.run([exe, "input.json", "out.json"], cwd=d, capture_output=True, timeout=120)
        if p.returncode:
            raise RuntimeError(p.stderr.decode(errors="replace")[-500:])
        out = json.loads((root / "out.json").read_text())
        assert out["status"] == "ok", out.get("error")
        art = root / out["artifact_dir"]

        def read(field, key):
            x = np.array(read_series(art, out, field, key))
            assert len(x) == len(outdoor) and np.isfinite(x).all()
            return x

        ta, tm = [read("thermal_temperature", k) for k in ("room", "mat")]
        xa, xm = [read("humidity_x", k) for k in ("room", "mat")]
        mi, mo = [read("vent_mass_flow_rate", k) for k in ("outside->room", "room->sink")]
        assert np.all(mi > 0.)
        g = .002 * (xa - xm)
        flips = int(np.count_nonzero(g[1:] * g[:-1] < 0.))
        water_room = 120 / dt * np.diff(xa, prepend=.008) + mo * xa - mi * outdoor + g
        water_mat = 50 / dt * np.diff(xm, prepend=.008) - g
        vapor = lambda t: 2500800. + 1846. * t
        heat = g * (2500800. if mode == "sensible" else vapor(np.where(g > 0, ta, tm)))
        air = 10 * (ta - 20.) + 1006. * (mo * ta - mi * 20.)
        if mode != "sensible":
            air += heat + mo * xa * vapor(ta) - mi * outdoor * vapor(20.)
            air += 120 / dt * np.diff(xa * vapor(ta), prepend=.008 * vapor(20.))
        material = 10 * (tm - 20.) - heat
        residuals = [float(np.max(np.abs(x))) for x in (mi - mo, water_room, water_mat, air, material)]
        files = {p.name: sha256(p.read_bytes()).hexdigest() for p in art.glob("*.f32.bin")}
        assert files
        files["schema"] = sha256((art / "schema.json").read_bytes()).hexdigest()
        counts = [out["metrics"][k] for k in ("coupled_iterations", "outer_iterations")]
        return files, counts, flips, residuals


def main():
    errors = []
    worst = np.zeros(5)
    total = 0
    for args in product((60, 300, 3600), (1., .5), (False, True), ("sensible", "enthalpy", "moist")):
        try:
            data, outdoor = model(*args)
            outputs = [check(Path("binaries", v, "vtsimnx_solver").resolve(), data, outdoor, args[0], args[3])
                       for v in ("base", "main", "head")]
            assert outputs[0] == outputs[1] == outputs[2], "revision difference"
            _, counts, flips, residuals = outputs[0]
            print("phase", args, counts, flips, residuals, flush=True)
            assert flips >= 6, flips
            assert all(r < lim for r, lim in zip(residuals, (1e-8, 2e-9, 1e-9, .005, .001))), residuals
            worst = np.maximum(worst, residuals)
            total += flips
        except Exception as exc:
            errors.append((args, repr(exc)))
            print("failed", args, repr(exc), flush=True)
    print("phase_summary", len(errors), total, worst.tolist(), flush=True)
    assert not errors, errors[:2]


if __name__ == "__main__":
    main()
