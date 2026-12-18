"""Annual HVAC rollout checks on the stored fixed-ventilation AC4 house (#320)."""
import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

import app.solver_runner as sr
from app.builder import build_config
from tools.rac_criepi_standard_house import SOURCE, load_standard_house_source
from .conftest import requires_solver
from .helpers import read_series_matrix


@pytest.mark.physics
@requires_solver
def test_annual_ac4_modes(monkeypatch, solver_workdir, capsys):
    raw = load_standard_house_source()
    config = build_config(deepcopy(raw), output_path=None)
    config["simulation"].setdefault("log", {})["verbosity"] = 0
    assert raw["simulation"]["index"]["timestep"] == 3600
    units = {u["key"]: u for u in raw["aircon"]}
    assert len(units) == 4
    for key in list(os.environ):
        if key.startswith("VTSIMNX_BETA_"):
            monkeypatch.delenv(key)

    def report(**values):
        with capsys.disabled():
            print("annual-ac4", json.dumps(values, sort_keys=True), flush=True)

    report(source=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
           solver=hashlib.sha256(Path(sr.SOLVER_EXE).read_bytes()).hexdigest(),
           models=[u.get("model") for u in units.values()],
           pressure=raw["simulation"].get("calc_flag", {}).get("p"))

    def run(name, mode=None, constraints=False):
        with monkeypatch.context() as env:
            if mode:
                env.setenv("VTSIMNX_BETA_COUPLING", mode)
            if constraints:
                env.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
            out = sr.run_solver(deepcopy(config), run_id=name, write_manifest=False)
        assert out.get("status") == "ok", out.get("error") or out.get("error_code")
        art = sr.resolve_artifact_path(str(out["artifact_dir"]))

        def read(field):
            keys, rows = read_series_matrix(art, out, "aircon_" + field)
            data = np.asarray(rows, dtype=float)[:, [keys.index(k) for k in units]]
            assert data.shape == (8760, 4) and np.isfinite(data).all()
            return data

        q, latent, power, unmet = map(read, ("sensible_heat", "latent_heat", "power", "temperature_unmet"))
        assert np.all(power >= 0.)
        modes = np.column_stack([u["mode"] for u in units.values()])
        assert modes.shape == power.shape
        heat = np.isin(modes.astype(str), ["1", "HEATING"])
        cool = np.isin(modes.astype(str), ["2", "COOLING"])
        assert heat.any() and cool.any()
        assert np.all((q + latent)[~(heat | cool)] == 0.)
        stats = out.get("metrics", {}).get("auto_hvac", {})
        report(case=name, heating_kWh=abs(q[heat]).sum()/1000,
               cooling_kWh=(abs(q[cool])+abs(latent[cool])).sum()/1000,
               power_kWh=power.sum()/1000, max_unmet_K=abs(unmet).max(),
               unmet_unit_hours=int((abs(unmet) > .1).sum()),
               newton=stats.get("newton_accepted"), fallback=stats.get("fallback"))
        return np.stack([q, latent, power, unmet])

    run("default")
    sequential = run("sequential", "sequential_hvac")
    automatic = run("auto", "auto_hvac")
    run("limited", "auto_hvac", True)
    # Fixed ventilation has no pressure system for Newton to solve.
    np.testing.assert_array_equal(automatic, sequential)
