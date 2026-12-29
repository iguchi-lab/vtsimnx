import json

import pytest

from app.builder import build_config


def test_build_config_minimal(tmp_path, minimal_input_config):
    out_path = tmp_path / "parsed.json"
    out = build_config(minimal_input_config, output_path=str(out_path))
    assert out_path.exists()
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    # 基本キーが揃っている
    assert set(saved.keys()) >= {"simulation", "nodes", "ventilation_branches", "thermal_branches"}
    # 返り値も辞書で一致（キーの一部だけ検証）
    assert "simulation" in out and "nodes" in out


def test_builder_surface_layer_method_rejects_removed_json_option():
    raw = {
        "builder": {"surface_layer_method": "response"},
        "simulation": {
            "index": {"start": "2000-01-01T00:00:00", "end": "2000-01-01T00:00:00", "timestep": 60, "length": 2},
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
            "calc_flag": {"p": False, "t": False, "x": False, "c": False},
        },
        "nodes": [{"key": "A", "t": 20.0}, {"key": "B", "t": 0.0}],
        "ventilation_branches": [],
        "thermal_branches": [],
        "surfaces": [
            {
                "key": "A->B",
                "part": "wall",
                "area": 10.0,
                "u_value": 0.5,
            }
        ],
        "aircon": [],
    }

    with pytest.raises(ValueError, match="rc"):
        build_config(raw, output_path=None, surface_layer_method="rc")


def test_moisture_capacity_does_not_force_calc_x_on_aircon():
    """湿気容量で室の calc_x は立つが、空調は supplyX 固定境界のため calc_x=false。"""
    raw = {
        "simulation": {
            "index": {"start": "2025-01-01T00:00:00Z", "end": "2025-01-01T01:00:00Z", "timestep": 60, "length": 1},
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
            "calc_flag": {"p": False, "t": False, "x": False, "c": False},
        },
        "nodes": [
            {"key": "室1", "t": 22.0, "moisture_capacity": 1.0, "moisture_capacity_unit": "kg/(kg/kg)"},
            {"key": "外気", "t": 5.0},
        ],
        "ventilation_branches": [],
        "thermal_branches": [],
        "aircon": [
            {
                "key": "AC1",
                "set": "室1",
                "outside": "外気",
                "pre_temp": 24.0,
                "mode": "heating",
                "model": "dummy",
            }
        ],
    }

    out = build_config(raw, add_surface=False, add_capacity=False, add_moisture_capacity=True)
    room = next(n for n in out["nodes"] if n["key"] == "室1")
    ac = next(n for n in out["nodes"] if n["key"] == "AC1")
    assert room.get("calc_x") is True
    assert ac.get("calc_x") is not True
    assert any(n["key"] == "室1_mx" for n in out["nodes"])
    assert out["simulation"]["calc_flag"]["x"] is True


def test_add_moisture_capacity_false_strips_fields_and_does_not_force_calc_x():
    """False は湿気容量無効: フィールド除去し、calc_x 強制も _mx 展開もしない。"""
    raw = {
        "simulation": {
            "index": {"start": "2025-01-01T00:00:00Z", "end": "2025-01-01T01:00:00Z", "timestep": 60, "length": 1},
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
            "calc_flag": {"p": False, "t": False, "x": False, "c": False},
        },
        "nodes": [
            {"key": "室1", "t": 22.0, "moisture_capacity": 1.0, "moisture_capacity_unit": "kg/(kg/kg)"},
            {"key": "外気", "t": 5.0},
        ],
        "ventilation_branches": [],
        "thermal_branches": [],
        "aircon": [
            {
                "key": "AC1",
                "set": "室1",
                "outside": "外気",
                "pre_temp": 24.0,
                "mode": "heating",
                "model": "dummy",
            }
        ],
    }

    out = build_config(raw, add_surface=False, add_capacity=False, add_moisture_capacity=False)
    room = next(n for n in out["nodes"] if n["key"] == "室1")
    ac = next(n for n in out["nodes"] if n["key"] == "AC1")
    assert "moisture_capacity" not in room
    assert "moisture_capacity_unit" not in room
    assert room.get("calc_x") is not True
    assert ac.get("calc_x") is not True
    assert not any(n["key"] == "室1_mx" for n in out["nodes"])
    assert out["simulation"]["calc_flag"]["x"] is False


def test_add_moisture_capacity_false_strips_unit_only():
    raw = {
        "simulation": {
            "index": {"start": "2025-01-01T00:00:00Z", "end": "2025-01-01T01:00:00Z", "timestep": 60, "length": 1},
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
            "calc_flag": {"p": False, "t": False, "x": False, "c": False},
        },
        "nodes": [{"key": "室1", "t": 22.0, "moisture_capacity_unit": "kg/(kg/kg)"}],
        "ventilation_branches": [],
        "thermal_branches": [],
    }
    out = build_config(raw, add_surface=False, add_aircon=False, add_capacity=False, add_moisture_capacity=False)
    room = next(n for n in out["nodes"] if n["key"] == "室1")
    assert "moisture_capacity_unit" not in room


def test_moisture_capacity_unit_only_errors_when_enabled():
    raw = {
        "simulation": {
            "index": {"start": "2025-01-01T00:00:00Z", "end": "2025-01-01T01:00:00Z", "timestep": 60, "length": 1},
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
            "calc_flag": {"p": False, "t": False, "x": False, "c": False},
        },
        "nodes": [{"key": "室1", "t": 22.0, "moisture_capacity_unit": "kg/(kg/kg)"}],
        "ventilation_branches": [],
        "thermal_branches": [],
    }
    with pytest.raises(ValueError, match="moisture_capacity_unit without moisture_capacity"):
        build_config(raw, add_surface=False, add_aircon=False, add_capacity=False, add_moisture_capacity=True)


def test_moisture_capacity_rejects_non_positive():
    raw = {
        "simulation": {
            "index": {"start": "2025-01-01T00:00:00Z", "end": "2025-01-01T01:00:00Z", "timestep": 60, "length": 1},
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
            "calc_flag": {"p": False, "t": False, "x": False, "c": False},
        },
        "nodes": [
            {"key": "室1", "t": 22.0, "moisture_capacity": -1.0, "moisture_capacity_unit": "kg/(kg/kg)"}
        ],
        "ventilation_branches": [],
        "thermal_branches": [],
    }
    with pytest.raises(ValueError, match="moisture_capacity must be finite and > 0"):
        build_config(raw, add_surface=False, add_aircon=False, add_capacity=False, add_moisture_capacity=True)


def test_builder_flags_can_be_set_in_json_builder_section_and_overridden_by_args():
    raw = {
        "builder": {
            # builder内で surfaces 展開のON/OFFを制御できる
            "add_surface": False,
        },
        "simulation": {
            "index": {"start": "2000-01-01T00:00:00", "end": "2000-01-01T00:00:00", "timestep": 60, "length": 1},
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
            "calc_flag": {"p": False, "t": False, "x": False, "c": False},
        },
        "nodes": [{"key": "室内", "t": 22.0}, {"key": "外部", "t": 5.0}],
        "ventilation_branches": [],
        "thermal_branches": [],
        "surfaces": [{"key": "室内->外部", "part": "wall", "area": 2.0, "u_value": 1.0}],
    }

    # builder.add_surface=false なので surface由来の layer ノードが追加されない
    out1 = build_config(raw, output_path=None, add_aircon=False, add_capacity=False, add_surface=None)
    node_keys1 = {n["key"] for n in out1["nodes"]}
    assert "室内-外部_wall_s" not in node_keys1

    # 引数で明示すれば上書きできる
    out2 = build_config(raw, output_path=None, add_aircon=False, add_capacity=False, add_surface=True)
    node_keys2 = {n["key"] for n in out2["nodes"]}
    assert "室内-外部_wall_s" in node_keys2


def test_builder_can_disable_nocturnal_loss_generation_and_be_overridden_by_args():
    raw = {
        "builder": {
            "add_surface": True,
            "add_surface_nocturnal": False,
        },
        "simulation": {
            "index": {"start": "2000-01-01T00:00:00", "end": "2000-01-01T00:00:00", "timestep": 60, "length": 1},
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
            "calc_flag": {"p": False, "t": False, "x": False, "c": False},
        },
        "nodes": [{"key": "室内", "t": 22.0}, {"key": "外部", "t": 5.0}],
        "ventilation_branches": [],
        "thermal_branches": [],
        "surfaces": [
            {
                "key": "室内->外部",
                "part": "wall",
                "area": 2.0,
                "u_value": 1.0,
                # 夜間放射（W/m2）を入れておく
                "nocturnal": [10.0],
            }
        ],
    }

    out1 = build_config(raw, output_path=None, add_aircon=False, add_capacity=False, add_surface=None)
    assert not any(b.get("subtype") == "nocturnal_loss" for b in out1.get("thermal_branches", []))

    out2 = build_config(
        raw,
        output_path=None,
        add_aircon=False,
        add_capacity=False,
        add_surface=True,
        add_surface_nocturnal=True,
    )
    assert any(b.get("subtype") == "nocturnal_loss" for b in out2.get("thermal_branches", []))


def test_builder_can_exclude_glass_from_indoor_radiation():
    raw = {
        "builder": {
            "add_surface": True,
            "add_surface_radiation": True,
        },
        "simulation": {
            "index": {"start": "2000-01-01T00:00:00", "end": "2000-01-01T00:00:00", "timestep": 60, "length": 1},
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
            "calc_flag": {"p": False, "t": False, "x": False, "c": False},
        },
        "nodes": [{"key": "室内", "t": 22.0}, {"key": "外部1", "t": 5.0}, {"key": "外部2", "t": 5.0}],
        "ventilation_branches": [],
        "thermal_branches": [],
        "surfaces": [
            {"key": "室内->外部1", "part": "wall", "area": 2.0, "u_value": 1.0},
            {"key": "室内->外部2", "part": "glass", "area": 2.0, "u_value": 2.0},
        ],
    }

    out_include = build_config(
        raw,
        output_path=None,
        add_aircon=False,
        add_capacity=False,
        add_surface_radiation=True,
        add_surface_radiation_exclude_glass=False,
    )
    rad_include = [b for b in out_include.get("thermal_branches", []) if b.get("subtype") == "radiation"]
    assert any("glass" in str(b.get("key", "")) for b in rad_include)

    out_exclude = build_config(
        raw,
        output_path=None,
        add_aircon=False,
        add_capacity=False,
        add_surface_radiation=True,
        add_surface_radiation_exclude_glass=True,
    )
    rad_exclude = [b for b in out_exclude.get("thermal_branches", []) if b.get("subtype") == "radiation"]
    assert len(rad_exclude) == 0


def test_indoor_radiation_includes_target_side_surface_nodes():
    # 室内放射は「基準室に接する全表面（start/end両側）」を対象にする。
    # つまり B->A の surface でも A 側表面ノードは A 室の放射回路へ入る。
    raw = {
        "simulation": {
            "index": {"start": "2000-01-01T00:00:00", "end": "2000-01-01T00:00:00", "timestep": 60, "length": 1},
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
            "calc_flag": {"p": False, "t": False, "x": False, "c": False},
        },
        "nodes": [{"key": "A", "t": 22.0}, {"key": "B", "t": 22.0}, {"key": "外部", "t": 5.0}],
        "ventilation_branches": [],
        "thermal_branches": [],
        "surfaces": [
            {"key": "A->外部", "part": "wall", "area": 10.0, "u_value": 1.0},
            {"key": "B->A", "part": "wall", "area": 5.0, "u_value": 1.0},
        ],
    }

    out = build_config(
        raw,
        output_path=None,
        add_aircon=False,
        add_capacity=False,
        add_surface=True,
        add_surface_radiation=True,
    )

    rad_keys = [str(b.get("key", "")) for b in out.get("thermal_branches", []) if b.get("subtype") == "radiation"]
    assert any("A-外部_wall_s" in k and "A-B_wall_s" in k for k in rad_keys)


def test_indoor_radiation_skips_surfaces_on_outdoor_only_endpoints():
    # key の左側が室内。右側にしか現れない外気の屋外側どうしには付けない。
    # 室内は calc_t なし（固定温度）でも放射枝を付ける。
    raw = {
        "simulation": {
            "index": {"start": "2000-01-01T00:00:00", "end": "2000-01-01T00:00:00", "timestep": 60, "length": 1},
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
            "calc_flag": {"p": False, "t": False, "x": False, "c": False},
        },
        "nodes": [
            {"key": "室内", "t": 22.0},
            {"key": "床下", "t": 10.0, "calc_t": True},
            {"key": "外部", "t": 5.0},
        ],
        "ventilation_branches": [],
        "thermal_branches": [],
        "surfaces": [
            {"key": "室内->外部", "part": "wall", "area": 10.0, "u_value": 1.0, "comment": "south"},
            {"key": "室内->外部", "part": "ceiling", "area": 8.0, "u_value": 1.0, "comment": "roof"},
            {"key": "床下->外部", "part": "floor", "area": 12.0, "u_value": 1.0, "comment": "slab"},
            {"key": "床下->外部", "part": "wall", "area": 4.0, "u_value": 1.0, "comment": "crawl"},
        ],
    }

    out = build_config(
        raw,
        output_path=None,
        add_aircon=False,
        add_capacity=False,
        add_surface=True,
        add_surface_radiation=True,
    )
    rad = [b for b in out.get("thermal_branches", []) if b.get("subtype") == "radiation"]
    rad_keys = [str(b.get("key", "")) for b in rad]
    assert len(rad) == 2
    assert any("室内-外部_wall_s" in k and "室内-外部_ceiling_s" in k for k in rad_keys)
    assert any("床下-外部_floor_s" in k and "床下-外部_wall_s" in k for k in rad_keys)
    assert all(not k.startswith("外部-") and "->外部-" not in k for k in rad_keys)


def test_glass_solar_distribution_includes_target_side_surface_nodes():
    raw = {
        "simulation": {
            "index": {"start": "2000-01-01T00:00:00", "end": "2000-01-01T00:00:00", "timestep": 60, "length": 1},
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
            "calc_flag": {"p": False, "t": False, "x": False, "c": False},
        },
        "nodes": [{"key": "LD", "t": 22.0}, {"key": "ホール", "t": 22.0}, {"key": "外部", "t": 5.0}],
        "ventilation_branches": [],
        "thermal_branches": [],
        "surfaces": [
            {"key": "LD->外部", "part": "glass", "area": 2.0, "u_value": 2.0, "solar": [100.0]},
            {"key": "ホール->LD", "part": "wall", "area": 4.0, "u_value": 1.0, "eta": 1.0},
            {"key": "LD->外部", "part": "floor", "area": 4.0, "u_value": 1.0, "eta": 1.0},
        ],
    }

    out = build_config(
        raw,
        output_path=None,
        add_aircon=False,
        add_capacity=False,
        add_surface=True,
        add_surface_solar=True,
    )
    solar_keys = [str(b.get("key", "")) for b in out.get("thermal_branches", []) if b.get("subtype") == "solar_gain"]
    assert any("void->LD-ホール_wall_s" in k for k in solar_keys)


@pytest.mark.parametrize("tau", [0, -1, float("inf"), float("nan"), "bad"])
def test_moisture_invalid_time_constant(tau):
    from app.builder.moisture_capacity import process_moisture_capacities

    with pytest.raises(ValueError, match="moisture_time_constant_s"):
        process_moisture_capacities([dict(key="A", moisture_capacity=100, moisture_time_constant_s=tau)], 60)


def test_moisture_time_constant_compatibility():
    from app.builder.moisture_capacity import process_moisture_capacities, strip_moisture_capacity_fields

    node = dict(key="A", moisture_time_constant_s=3600)
    with pytest.raises(ValueError, match="moisture_time_constant_s without moisture_capacity"):
        process_moisture_capacities([node], 60)
    strip_moisture_capacity_fields([node])
    assert node == {"key": "A"}
    for settings, tau in [({}, 60), ({"moisture_time_constant_s": 3600}, 3600)]:
        room = dict(key="A", moisture_capacity=12, moisture_capacity_unit="kg/(kg/kg)", **settings)
        _, branches = process_moisture_capacities([room], 60)
        assert branches[0]["moisture_conductance"] == 12 / tau
        assert room == {"key": "A", "calc_x": True}
