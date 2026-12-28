"""
surfaces モジュールの内部ヘルパー（_get_air_v_capa, _build_layer_node_dict,
_apply_*_layer）のユニットテスト。
"""
import pytest

from app.builder.surface_constants import DEFAULT_AIR_V_CAPA
from app.builder.surface_layers import (
    _get_air_v_capa,
    _build_layer_node_dict,
    _apply_ventilated_layer,
    _apply_hollow_layer,
    _apply_normal_layer,
)


# --- _get_air_v_capa ---


def test_get_air_v_capa_returns_default_when_empty():
    assert _get_air_v_capa({}) == DEFAULT_AIR_V_CAPA


def test_get_air_v_capa_returns_explicit_air_v_capa():
    assert _get_air_v_capa({"air_v_capa": 1500.0}) == 1500.0


def test_get_air_v_capa_accepts_v_capa_air_alias():
    assert _get_air_v_capa({"v_capa_air": 1400.0}) == 1400.0


def test_get_air_v_capa_returns_default_when_negative():
    assert _get_air_v_capa({"air_v_capa": -1.0}) == DEFAULT_AIR_V_CAPA


# --- _build_layer_node_dict ---


def test_build_layer_node_dict_has_required_keys():
    d = _build_layer_node_dict("A-B_s", "surface", 100.0, None)
    assert d["key"] == "A-B_s"
    assert d["subtype"] == "surface"
    assert d["thermal_mass"] == 100.0
    assert d["calc_t"] is True
    assert d["type"] == "layer"
    assert "t" not in d


def test_build_layer_node_dict_sets_initial_t():
    d = _build_layer_node_dict("A-B_wall_s", "surface", 50.0, 20.0)
    assert d["t"] == 20.0


def test_build_layer_node_dict_no_t_when_unspecified():
    d = _build_layer_node_dict("A-B_wall_s", "surface", 50.0, None)
    assert "t" not in d


# --- _apply_hollow_layer ---


def test_apply_hollow_layer_returns_half_capacity_and_conduction():
    layer = {"thermal_resistance": 0.2, "t": 0.05}
    add_left, add_right, branches = _apply_hollow_layer(
        layer, 0, "L", "R", 10.0, "pre", "S"
    )
    # 10 * 0.05 * 1298 / 2 = 324.5
    assert abs(add_left - 324.5) < 1e-9
    assert abs(add_right - 324.5) < 1e-9
    assert len(branches) == 1
    assert branches[0]["key"] == "L->R"
    assert branches[0]["subtype"] == "conduction"
    assert abs(branches[0]["conductance"] - (10.0 / 0.2)) < 1e-9


def test_apply_hollow_layer_raises_when_t_missing():
    with pytest.raises(ValueError, match="requires positive 't'"):
        _apply_hollow_layer(
            {"thermal_resistance": 0.2}, 0, "L", "R", 10.0, "pre", "S"
        )


def test_apply_hollow_layer_raises_when_resistance_missing():
    with pytest.raises(ValueError, match="requires.*thermal_resistance"):
        _apply_hollow_layer(
            {"t": 0.05}, 0, "L", "R", 10.0, "pre", "S"
        )


# --- _apply_ventilated_layer ---


def test_apply_ventilated_layer_returns_center_node_and_three_branches():
    layer = {"t": 0.05, "alpha_c1": 3.0, "alpha_c2": 4.0, "alpha_r": 5.0}
    extra, branches = _apply_ventilated_layer(
        layer, 0, "L", "R", 10.0, "pre", "S"
    )
    assert len(extra) == 1
    assert extra[0][0] == "pre_1_vent"
    assert extra[0][1] == "internal"
    assert abs(extra[0][2] - (10.0 * 0.05 * DEFAULT_AIR_V_CAPA)) < 1e-9
    assert len(branches) == 3
    assert branches[0]["subtype"] == "convection"
    assert branches[1]["subtype"] == "convection"
    assert branches[2]["subtype"] == "radiation"


def test_apply_ventilated_layer_raises_when_t_missing():
    with pytest.raises(ValueError, match="requires positive 't'"):
        _apply_ventilated_layer(
            {"alpha_c1": 3.0}, 0, "L", "R", 10.0, "pre", "S"
        )


# --- _apply_normal_layer ---


def test_apply_normal_layer_returns_half_capacity_and_conduction():
    layer = {"lambda": 1.0, "t": 0.1, "v_capa": 1000.0}
    add_left, add_right, branches = _apply_normal_layer(
        layer, 0, "L", "R", 10.0, "S"
    )
    # 10 * 1000 * 0.1 / 2 = 500
    assert abs(add_left - 500.0) < 1e-9
    assert abs(add_right - 500.0) < 1e-9
    assert len(branches) == 1
    assert branches[0]["conductance"] == 10.0 * 1.0 / 0.1


def test_apply_normal_layer_raises_when_lambda_missing():
    with pytest.raises(ValueError, match="requires lambda, t, v_capa"):
        _apply_normal_layer(
            {"t": 0.1, "v_capa": 1000.0}, 0, "L", "R", 10.0, "S"
        )


@pytest.mark.parametrize("wall", [
    {"u_value": 1.},
    {"layers": [{"lambda": 1., "t": .1, "v_capa": 1000.}] * 2},
])
def test_surface_initial_temperature_uses_full_endpoint_names(wall):
    from app.builder.surface_layers import process_surface

    nodes, _ = process_surface(
        {"key": "1F-LD->2F-B", "area": 5., "part": "wall", **wall},
        {"1F": 20., "1F-LD": 5., "2F-B": 0.},
    )
    assert [node["t"] for node in nodes] == [5.] * (len(nodes) - 1) + [0.]
