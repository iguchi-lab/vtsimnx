"""Human heat and moisture at the accepted temperature, including AUTO changes."""
import numpy as np
import pytest

from app.builder import build_config
from app.builder.validate import ConfigFileError
from app.schemas.config import OccupantModel
from tests_py.test_aircon_saturation import isolated_solver, run  # noqa: F401
from tests_py.test_dual_auto import dual_case


@pytest.mark.parametrize("bad", [
    {"count": -1}, {"count": [1, -1]}, {"count": []}, {"slope_W_K": -1},
    {"total_W": 50}, {"radiation": 1.1}, {"count": float("inf")}, {"typo": 0},
])
def test_bad_occupancy(bad):
    with pytest.raises(ValueError):
        OccupantModel.model_validate({"room": "room", "count": 1, **bad})


def test_schedule_length():
    raw = dual_case()
    raw["occupants"] = [{"room": "room", "count": [1, 2]}]
    with pytest.raises(ConfigFileError, match="counts"):
        build_config(raw)


@pytest.mark.parametrize("wet", [False, True])
@pytest.mark.parametrize("gradient", [3.6, 30.])
def test_auto_replay(wet, gradient):
    raw = dual_case()
    raw["simulation"].setdefault("coupling", {})["moist_enthalpy_enabled"] = wet
    counts = np.array([0., .5, 1., 1., 1., 2., 2., .25])
    raw["occupants"] = [{"room": "room", "count": counts.tolist(), "slope_W_K": gradient}]
    dynamic = run(raw)
    t = dynamic("thermal_temperature", "room")
    q = counts * np.clip(62 + gradient * (24 - t), 0, 106)
    w = (106 * counts - q) / ((2500800 + 1846 * t) if wet else 2501100)
    # Prescribe the converged heat and water explicitly as an independent check.
    del raw["occupants"]
    sensible = q
    raw["heat_source"] = [{"room": "room", "generation_rate": sensible.tolist(),
                           "convection": 1., "radiation": 0.}]
    raw["humidity_source"] = [{"room": "room", "generation_rate": w.tolist()}]
    replay = run(raw)
    for name, key, tol in [("thermal_temperature", "room", 2e-5), ("humidity_x", "room", 1e-7),
                           ("aircon_operating_mode", "AC", 0), ("aircon_sensible_heat", "AC", .02)]:
        np.testing.assert_allclose(dynamic(name, key), replay(name, key), rtol=0, atol=tol)


@pytest.mark.parametrize("wet", [False, True])
def test_schur_radiant_gain_replay(wet):
    """Reusing wall factors across changes of occupancy must preserve surface inputs."""
    import app.solver_runner as sr
    from tests_py.physics.helpers import read_series

    raw = dual_case()
    raw["simulation"].setdefault("coupling", {})["moist_enthalpy_enabled"] = wet
    raw["nodes"].append(dict(key="panel", t=23., calc_t=True))
    raw["thermal_branches"].extend([
        dict(key="outside->panel", conductance=4.),
        dict(key="panel->room", conductance=12.),
    ])
    counts = np.array([1., 0., 2., .25, 0., 1.5, 1., 0.])

    def build():
        return build_config(raw, output_path=None, add_surface=False, add_aircon=True,
                            add_capacity=False, add_moisture_capacity=False)

    raw["occupants"] = [dict(room="room", count=counts.tolist())]
    model = build()
    model["occupants"][0]["weights"] = {"room": .5, "panel": .5}
    out = sr.run_solver(model)
    assert out["status"] == "ok"
    art = sr.resolve_artifact_path(out["artifact_dir"])
    t = np.asarray(read_series(art, out, "thermal_temperature", "room"))
    sensible = counts * np.clip(62 + 3.6 * (24 - t), 0., 106.)
    water = (106 * counts - sensible) / ((2500800 + 1846 * t) if wet else 2501100)
    del raw["occupants"]
    raw["heat_source"] = [dict(room=k, generation_rate=(sensible * .5).tolist(),
                               convection=1., radiation=0.) for k in ("panel", "room")]
    raw["humidity_source"] = [dict(room="room", generation_rate=water.tolist())]
    explicit = run(raw)
    for field, key, tol in (("thermal_temperature", "room", 2e-5),
                            ("thermal_temperature", "panel", 2e-5),
                            ("humidity_x", "room", 1e-7), ("aircon_sensible_heat", "AC", .02)):
        np.testing.assert_allclose(read_series(art, out, field, key), explicit(field, key),
                                   atol=tol, rtol=0)
