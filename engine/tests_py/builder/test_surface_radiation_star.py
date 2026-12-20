"""室内放射の星形展開が、面どうしを総当たりに結ぶ式 (8-6) と等価であること。"""
from copy import deepcopy

import numpy as np
import pytest

import app.builder.surfaces as surfaces
from app.builder import build_config
from tests_py.physics.helpers import read_series_matrix, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401

AREAS = [12.0, 9.0, 20.0, 20.0, 1.8]


def raw_room(count=5, length=24, extra_nodes=()):
    """外気温が変わる1室。層のある壁4枚と窓。"""
    layers = [{"lambda": 0.16, "t": 0.0125, "v_capa": 830000.0}, {"lambda": 0.04, "t": 0.1, "v_capa": 8000.0}]
    faces = [
        {"key": f"室->外部 || 面{i}", "part": part, "area": area,
         **({"u_value": 2.5} if part == "glass" else {"layers": deepcopy(layers)})}
        for i, (part, area) in enumerate(zip(["wall", "wall", "ceiling", "floor", "glass"], AREAS))
    ][:count]
    faces[0]["nocturnal"] = [40.0] * length
    return {
        "simulation": {
            "index": {"start": "2000-01-01 00:00:00", "end": f"2000-01-01 {length - 1:02d}:00:00",
                      "timestep": 3600, "length": length},
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-9, "convergence": 1e-9},
            "calc_flag": {"p": False, "t": True, "x": False, "c": False},
        },
        "nodes": [
            {"key": "室", "t": 22.0, "calc_t": True, "thermal_mass": 60000.0},
            {"key": "外部", "t": [5.0 + 6.0 * np.sin(h / 4.0) for h in range(length)]},
            *extra_nodes,
        ],
        "ventilation_branches": [],
        "thermal_branches": [],
        "surfaces": faces,
    }


def radiation(built):
    return [b for b in built["thermal_branches"] if b.get("subtype") == "radiation"]


def pairwise(monkeypatch):
    monkeypatch.setattr(surfaces, "MIN_STAR_SURFACES", 10**9)


def test_eliminating_the_hub_restores_the_pairwise_conductance():
    faces = [(f"s{i}", a) for i, a in enumerate(AREAS)]
    hub, branches = surfaces.process_radiation_star("室_radiation", faces, verbose=False)
    assert hub["calc_t"] and hub["thermal_mass"] == 0.0
    g = {b["key"].split("->")[1]: b["conductance"] for b in branches}
    total = sum(g.values())
    pairs = surfaces.process_radiation("室", faces, verbose=False)
    assert len(pairs) == 10 and len(branches) == 5
    for b in pairs:
        i, j = b["key"].split("->")
        assert g[i] * g[j] / total == pytest.approx(b["conductance"], rel=1e-12)


@pytest.mark.parametrize("count, branches, hubs", [(2, 1, 0), (3, 3, 0), (4, 4, 1), (5, 5, 1)])
def test_star_is_used_only_where_it_reduces_branches(count, branches, hubs):
    built = build_config(raw_room(count), output_path=None)
    assert len(radiation(built)) == branches
    found = [n for n in built["nodes"] if n["key"].startswith("室_radiation")]
    assert len(found) == hubs
    if hubs:
        assert found[0]["type"] == "layer" and found[0]["t"] == 22.0


def test_hub_key_avoids_user_node():
    built = build_config(raw_room(extra_nodes=[{"key": "室_radiation", "t": 10.0}]), output_path=None)
    keys = [n["key"] for n in built["nodes"]]
    assert len(keys) == len(set(keys)) and "室_radiation_" in keys
    assert {b["source"] for b in radiation(built)} == {"室_radiation_"}


@pytest.mark.parametrize("reverse_layers", [False, True])
@pytest.mark.parametrize("solver", ["direct", "condensed"])
def test_star_reproduces_pairwise_solution(reverse_layers, solver, tmp_path, monkeypatch):
    raw = raw_room()
    raw["simulation"]["thermal_solver"] = solver
    if reverse_layers:
        for face in raw["surfaces"]:
            if "layers" in face:
                face["layers"].reverse()

    def solve(name):
        out, art = run_from_raw(raw_config=deepcopy(raw), run_id=name, tmp_base_dir=tmp_path)
        assert out["status"] == "ok"

        def series(name):
            keys, rows = read_series_matrix(art, out, name)
            return dict(zip(keys, np.array(rows).T))

        return ({**series("thermal_temperature"), **series("thermal_temperature_layer")},
                series("thermal_heat_rate_radiation"))

    star, spokes = solve("star")
    with monkeypatch.context() as m:
        pairwise(m)
        base, pairs = solve("pairwise")

    assert set(star) - set(base) == {"室_radiation"}
    for key, values in base.items():
        np.testing.assert_allclose(star[key], values, atol=1e-5, err_msg=key)

    faces = [k.split("->")[1] for k in spokes]
    mean = sum(a * star[k] for a, k in zip(AREAS, faces)) / sum(AREAS)
    np.testing.assert_allclose(star["室_radiation"], mean, atol=1e-5)
    # 面ごとの正味の放射受熱は、総当たりの枝を足したものと同じ
    for face in faces:
        net = sum(q * ((k.split("->")[1] == face) - (k.split("->")[0] == face)) for k, q in pairs.items())
        np.testing.assert_allclose(spokes[f"室_radiation->{face}"], net, atol=2e-3)
    np.testing.assert_allclose(sum(spokes.values()), 0.0, atol=1e-3)
