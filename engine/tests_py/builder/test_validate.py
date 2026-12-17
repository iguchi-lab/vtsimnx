import pytest

import app.builder.validate as validate


def test_validate_dict_minimal(minimal_input_config):
    out = validate.validate_dict(minimal_input_config)
    assert set(out.keys()) >= {"simulation", "nodes", "ventilation_branches", "thermal_branches"}


def test_validate_dict_collects_errors(minimal_input_config):
    # 故意に不正な thermal_branches を混ぜる（存在しないノード参照）
    cfg = dict(minimal_input_config)
    cfg["thermal_branches"] = [{"key": "X->Y", "conductance": 1.0}]
    try:
        validate.validate_dict(cfg)
        assert False, "ValidationError が発生すべき"
    except validate.ValidationError as e:
        # エラーメッセージが複数含まれる可能性があるが、最低限文字列であることを確認
        assert isinstance(str(e), str) and len(str(e)) > 0


def test_duplicate_key_rename_preserves_source_target_ventilation(minimal_simulation):
    cfg = {
        "simulation": minimal_simulation,
        "nodes": [{"key": "A"}, {"key": "B"}],
        "ventilation_branches": [
            {"key": "A->B", "vol": 0.01},
            {"key": "A->B", "vol": 0.02},
        ],
        "thermal_branches": [],
    }
    out = validate.validate_dict(cfg)
    keys = [b["key"] for b in out["ventilation_branches"]]
    assert all(k.startswith("A->B(") and k.endswith(")") for k in keys)
    assert all(b["source"] == "A" and b["target"] == "B" for b in out["ventilation_branches"])


def test_duplicate_key_rename_preserves_source_target_thermal(minimal_simulation):
    cfg = {
        "simulation": minimal_simulation,
        "nodes": [{"key": "B"}],
        "ventilation_branches": [],
        "thermal_branches": [
            {"key": "->B", "conductance": 1.0},
            {"key": "->B", "conductance": 2.0},
        ],
    }
    out = validate.validate_dict(cfg)
    keys = [b["key"] for b in out["thermal_branches"]]
    assert all(k.startswith("->B(") and k.endswith(")") for k in keys)
    assert all(b["source"] == "void" and b["target"] == "B" for b in out["thermal_branches"])


def test_invalid_chain_in_ventilation_raises(minimal_simulation):
    cfg = {
        "simulation": minimal_simulation,
        "nodes": [{"key": "A"}, {"key": "B"}],
        "ventilation_branches": [{"key": "A-B", "vol": 0.01}],  # "->" でない不正形式
        "thermal_branches": [],
    }
    with pytest.raises(validate.ValidationError):
        validate.validate_dict(cfg)


def test_validate_config_file_requires_all_sections(tmp_path):
    bad = {
        "simulation": {
            "index": {"start": "2025-01-01 00:00:00", "end": "2025-01-01 01:00:00", "timestep": 3600, "length": 1},
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
            "calc_flag": {"p": False, "t": False, "x": False, "c": False},
        },
        "nodes": [],
        "ventilation_branches": [],
        # "thermal_branches" が欠落
    }
    p = tmp_path / "bad.json"
    import json as _json
    p.write_text(_json.dumps(bad), encoding="utf-8")
    with pytest.raises(validate.ConfigFileError):
        validate.validate(str(p))


def test_unknown_fields_are_stripped(minimal_simulation):
    cfg = {
        "simulation": minimal_simulation,
        "nodes": [{"key": "A", "unknown_field": 123}],  # NodeType に無いフィールド
        "ventilation_branches": [
            {"key": "A->A2", "vol": 0.01, "unknown_x": True}
        ],
        "thermal_branches": [],
    }
    cfg["nodes"].append({"key": "A2"})
    out = validate.validate_dict(cfg)
    assert "unknown_field" not in out["nodes"][0]
    assert "unknown_x" not in out["ventilation_branches"][0]


def test_response_conduction_requires_area(minimal_simulation):
    cfg = {
        "simulation": minimal_simulation,
        "nodes": [{"key": "A", "t": 20.0}, {"key": "B", "t": 0.0}],
        "ventilation_branches": [],
        "thermal_branches": [
            {
                "key": "A->B",
                "type": "response_conduction",
                # area がない（per m2 係数のため必須）
                "resp_a_src": [5.0],
                "resp_b_src": [-5.0],
                "resp_a_tgt": [5.0],
                "resp_b_tgt": [-5.0],
                "resp_c_src": [],
                "resp_c_tgt": [],
            }
        ],
    }
    with pytest.raises(validate.ValidationError):
        validate.validate_dict(cfg)


def test_response_conduction_rejects_mismatched_coeff_lengths(minimal_simulation):
    cfg = {
        "simulation": minimal_simulation,
        "nodes": [{"key": "A", "t": 20.0}, {"key": "B", "t": 0.0}],
        "ventilation_branches": [],
        "thermal_branches": [
            {
                "key": "A->B",
                "type": "response_conduction",
                "area": 10.0,
                "resp_a_src": [5.0, 1.0],
                "resp_b_src": [-5.0],  # 長さ不一致
                "resp_a_tgt": [5.0],
                "resp_b_tgt": [-5.0],
                "resp_c_src": [],
                "resp_c_tgt": [],
            }
        ],
    }
    with pytest.raises(validate.ValidationError):
        validate.validate_dict(cfg)


def test_pressure_loss_accepts_k_total(minimal_simulation):
    cfg = {
        "simulation": minimal_simulation,
        "nodes": [{"key": "A"}, {"key": "B"}],
        "ventilation_branches": [
            {"key": "A->B", "type": "pressure_loss", "area": 0.1, "k_total": 6.0}
        ],
        "thermal_branches": [],
    }
    out = validate.validate_dict(cfg)
    b = out["ventilation_branches"][0]
    assert b["type"] == "pressure_loss"
    assert b["k_total"] == 6.0


def test_pressure_loss_computes_k_total_from_formula_and_lambda_alias(minimal_simulation):
    cfg = {
        "simulation": minimal_simulation,
        "nodes": [{"key": "A"}, {"key": "B"}],
        "ventilation_branches": [
            {
                "key": "A->B",
                "type": "pressure_loss",
                "area": 0.1,
                "lambda": 0.02,
                "length": 10.0,
                "diameter": 0.2,
                "zeta_total": 1.0,
            }
        ],
        "thermal_branches": [],
    }
    out = validate.validate_dict(cfg)
    b = out["ventilation_branches"][0]
    assert b["friction_factor"] == pytest.approx(0.02)
    assert b["k_total"] == pytest.approx(2.0)


def test_node_timeseries_broadcasts_length_one(minimal_simulation):
    length = int(minimal_simulation["index"]["length"])
    cfg = {
        "simulation": minimal_simulation,
        "nodes": [{"key": "A", "t": [21.0]}, {"key": "B", "t": 0.0}],
        "ventilation_branches": [],
        "thermal_branches": [{"key": "A->B", "conductance": 1.0}],
    }
    out = validate.validate_dict(cfg)
    a = next(n for n in out["nodes"] if n["key"] == "A")
    assert a["t"] == [21.0] * length


def test_node_timeseries_rejects_mismatched_length(minimal_simulation):
    cfg = {
        "simulation": minimal_simulation,
        "nodes": [{"key": "A", "t": [20.0, 21.0, 22.0]}, {"key": "B", "t": 0.0}],
        "ventilation_branches": [],
        "thermal_branches": [{"key": "A->B", "conductance": 1.0}],
    }
    # minimal_simulation length は通常 1 か小さい値。不一致なら ValidationError。
    length = int(minimal_simulation["index"]["length"])
    if length == 3:
        # たまたま一致する場合はスキップ相当の別ケースへ
        cfg["nodes"][0]["t"] = [20.0, 21.0]
    with pytest.raises(validate.ValidationError, match="timeseries length mismatch"):
        validate.validate_dict(cfg)


def test_vol_timeseries_rejects_mismatched_length(minimal_simulation):
    length = int(minimal_simulation["index"]["length"])
    bad = [0.01] * (length + 2 if length > 0 else 2)
    cfg = {
        "simulation": minimal_simulation,
        "nodes": [{"key": "A"}, {"key": "B"}],
        "ventilation_branches": [{"key": "A->B", "vol": bad}],
        "thermal_branches": [],
    }
    with pytest.raises(validate.ValidationError, match="timeseries length mismatch"):
        validate.validate_dict(cfg)


def test_humidity_generation_rejects_mismatched_length(minimal_simulation):
    length = int(minimal_simulation["index"]["length"])
    sim = dict(minimal_simulation)
    sim["calc_flag"] = {"p": True, "t": False, "x": True, "c": False}
    cfg = {
        "simulation": sim,
        "nodes": [{"key": "A", "calc_x": True}, {"key": "B"}],
        "ventilation_branches": [
            {"key": "A->B", "vol": 0.01, "humidity_generation": [0.1, 0.2]},
        ],
        "thermal_branches": [],
    }
    # length は 24。長さ2は不一致。
    assert length != 2
    with pytest.raises(validate.ValidationError, match="timeseries length mismatch"):
        validate.validate_dict(cfg)


def test_humidity_generation_normalizes_length_one(minimal_simulation):
    length = int(minimal_simulation["index"]["length"])
    sim = dict(minimal_simulation)
    sim["calc_flag"] = {"p": True, "t": False, "x": True, "c": False}
    cfg = {
        "simulation": sim,
        "nodes": [{"key": "A", "calc_x": True}, {"key": "B"}],
        "ventilation_branches": [
            {"key": "A->B", "vol": 0.01, "humidity_generation": [0.5]},
        ],
        "thermal_branches": [],
    }
    out = validate.validate_dict(cfg)
    hg = out["ventilation_branches"][0]["humidity_generation"]
    assert hg == [0.5] * length


def test_eta_array_is_rejected(minimal_simulation):
    cfg = {
        "simulation": minimal_simulation,
        "nodes": [{"key": "A"}, {"key": "B"}],
        "ventilation_branches": [{"key": "A->B", "vol": 0.1, "eta": [0.5]}],
        "thermal_branches": [],
    }
    with pytest.raises(validate.ValidationError, match="eta.*スカラー"):
        validate.validate_dict(cfg)


def test_enable_int_array_is_rejected(minimal_simulation):
    cfg = {
        "simulation": minimal_simulation,
        "nodes": [{"key": "A"}, {"key": "B"}],
        "ventilation_branches": [{"key": "A->B", "vol": 0.1, "enable": [1]}],
        "thermal_branches": [],
    }
    with pytest.raises(validate.ValidationError, match="enable"):
        validate.validate_dict(cfg)




def _state_series_cfg(minimal_simulation, room):
    return {
        "simulation": minimal_simulation,
        "nodes": [{"key": "O", "t": 0.0, "x": 0.01, "c": 1.0}, {"key": "R", "t": 20.0, **room}],
        "ventilation_branches": [{"key": "O->R", "vol": 0.01}],
        "thermal_branches": [{"key": "O->R", "conductance": 1.0}],
    }


def test_unknown_state_constant_series_collapses_to_initial_value(minimal_simulation):
    # calc_x / calc_c のノードの x・w・c は初期値。配列のまま渡すと solver が各時刻に解を上書きする。
    length = int(minimal_simulation["index"]["length"])
    room = {"calc_x": True, "calc_c": True, "v": 10.0,
            "x": [0.006] * length, "w": [0.006] * length, "c": [5.0] * length}
    out = validate.validate_dict(_state_series_cfg(minimal_simulation, room))
    r = next(n for n in out["nodes"] if n["key"] == "R")
    assert r["x"] == 0.006 and r["w"] == 0.006 and r["c"] == 5.0


@pytest.mark.parametrize("field,flag", [("x", "calc_x"), ("w", "calc_x"), ("c", "calc_c")])
def test_unknown_state_varying_series_is_rejected(minimal_simulation, field, flag):
    sim = dict(minimal_simulation)
    sim["index"] = dict(minimal_simulation["index"], length=2)
    room = {flag: True, "v": 10.0, field: [0.006, 0.007]}
    with pytest.raises(validate.ValidationError, match=f"{flag}=True"):
        validate.validate_dict(_state_series_cfg(sim, room))


def test_boundary_state_series_is_kept(minimal_simulation):
    sim = dict(minimal_simulation)
    sim["index"] = dict(minimal_simulation["index"], length=2)
    cfg = _state_series_cfg(sim, {"v": 10.0})
    cfg["nodes"][0]["x"] = [0.010, 0.012]
    cfg["nodes"][0]["c"] = [1.0, 2.0]
    out = validate.validate_dict(cfg)
    o = next(n for n in out["nodes"] if n["key"] == "O")
    assert o["x"] == [0.010, 0.012] and o["c"] == [1.0, 2.0]


@pytest.mark.parametrize("eta", [-0.1, 1.5, float("nan")])
def test_eta_out_of_range_is_rejected(minimal_simulation, eta):
    cfg = _state_series_cfg(minimal_simulation, {"v": 10.0})
    cfg["ventilation_branches"][0]["eta"] = eta
    with pytest.raises(validate.ValidationError, match="eta"):
        validate.validate_dict(cfg)


@pytest.mark.parametrize("basis", ["mixing_ratio", "per_volume"])
def test_concentration_basis_preserved(minimal_simulation, basis):
    from app.builder import build_config_with_warnings
    sim = {**minimal_simulation, "concentration_basis": basis}
    raw = {"simulation": sim, "nodes": [{"key": "R", "v": 30, "c": 1000, "calc_c": True}],
           "ventilation_branches": [], "thermal_branches": []}
    built, warnings = build_config_with_warnings(raw, output_path=None, add_surface=False, add_capacity=False)
    assert built["simulation"]["concentration_basis"] == basis
    assert not any("concentration_basis" in w for w in warnings)


def test_concentration_basis_missing_warns_and_invalid_fails(minimal_simulation):
    from app.builder import build_config_with_warnings
    raw = {"simulation": {**minimal_simulation}, "nodes": [{"key": "R", "v": 30, "c": 1000, "calc_c": True}],
           "ventilation_branches": [], "thermal_branches": []}
    _, warnings = build_config_with_warnings(raw, output_path=None, add_surface=False, add_capacity=False)
    assert any("concentration_basis" in w and "mixing_ratio" in w for w in warnings)
    raw["simulation"]["concentration_basis"] = "ppm"
    with pytest.raises((validate.ValidationError, ValueError), match="concentration_basis"):
        build_config_with_warnings(raw, output_path=None, add_surface=False, add_capacity=False)
