import app.builder.validate as validate


def test_validate_dict_with_warning_details_collects_unknown_field_and_duplicate_key():
    cfg = {
        "simulation": {
            "index": {"start": "2025-01-01T00:00:00Z", "end": "2025-01-01T01:00:00Z", "timestep": 60, "length": 1},
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
            "calc_flag": {"p": False, "t": False, "x": False, "c": False},
        },
        "nodes": [{"key": "A", "unknown_field": 123}, {"key": "B"}],
        "ventilation_branches": [
            {"key": "A->B", "vol": 0.01},
            {"key": "A->B", "vol": 0.02},
        ],
        "thermal_branches": [],
    }

    _out, _warnings, details = validate.validate_dict_with_warning_details(cfg)
    assert any(d.get("code") == "unknown_field_stripped" and d.get("field") == "unknown_field" for d in details)
    assert any(d.get("code") == "duplicate_key_renamed" and d.get("original_key") == "A->B" for d in details)




def test_intentional_duplicates_are_renamed_without_warning():
    """'key || コメント' で書き分けた枝と builder 生成の void-> 枝は、番号付けだけ行い警告しない。"""
    from app.builder import build_config_with_warning_details

    raw = {
        "simulation": {"index": {"start": "2026-01-01 00:00:00", "end": "2026-01-01 01:00:00",
                                 "timestep": 3600, "length": 2}},
        "nodes": [{"key": "A", "p": 0, "t": 20}, {"key": "B", "calc_p": True, "t": 20}],
        "ventilation_branches": [
            {"key": "A->B || 下端", "type": "gap", "a": 0.01, "n": 1.5},
            {"key": "A->B || 上端", "type": "gap", "a": 0.01, "n": 1.5},
            {"key": "B->A", "type": "gap", "a": 0.01, "n": 1.5},
            {"key": "B->A", "type": "gap", "a": 0.01, "n": 1.5},
        ],
        "surfaces": [{"key": "B->A", "part": "wall", "area": 10, "alpha_i": 4.4, "alpha_o": 17.9,
                      "layer_method": "rc", "layers": [{"lambda": 0.16, "t": 0.012, "v_capa": 715806}],
                      "solar": [100.0, 100.0], "nocturnal": 40}],
    }
    built, warnings, details = build_config_with_warning_details(raw, output_path=None)
    keys = [b["key"] for b in built["ventilation_branches"]]
    assert {"A->B(01)", "A->B(02)", "B->A(01)", "B->A(02)"} <= set(keys)
    duplicate_warnings = [w for w in warnings if "重複" in w]
    # 書き分けのない B->A だけが警告の対象
    assert duplicate_warnings and all("'B->A'" in w for w in duplicate_warnings)
    renamed = {d["original_key"] for d in details if d.get("code") == "duplicate_key_renamed"}
    assert {"A->B", "B->A"} <= renamed
    assert any(k.startswith("void->") for k in renamed)
