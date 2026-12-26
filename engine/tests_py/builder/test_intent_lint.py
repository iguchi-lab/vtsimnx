from app.builder.intent_lint import lint_raw_config


def _base():
    return {
        "simulation": {
            "index": {
                "start": "2025-01-01T00:00:00Z",
                "end": "2025-01-01T01:00:00Z",
                "timestep": 3600,
                "length": 2,
            }
        },
        "nodes": [
            {"key": "room", "t": 20.0, "calc_t": True, "v": 30.0, "thermal_mass": 36216.0},
            {"key": "outside", "t": 5.0},
        ],
        "ventilation_branches": [],
        "thermal_branches": [],
    }


def test_fixed_flow_supply_without_exhaust_warns():
    raw = _base()
    raw["ventilation_branches"] = [
        {"key": "outside->room", "type": "fixed_flow", "vol": 0.01},
    ]
    codes = {i["code"] for i in lint_raw_config(raw)}
    assert "fixed_flow_imbalance" in codes


def test_balanced_fixed_flow_does_not_warn():
    raw = _base()
    raw["ventilation_branches"] = [
        {"key": "outside->room", "type": "fixed_flow", "vol": 0.01},
        {"key": "room->outside", "type": "fixed_flow", "vol": 0.01},
    ]
    codes = {i["code"] for i in lint_raw_config(raw)}
    assert "fixed_flow_imbalance" not in codes


def test_calc_t_without_capacity_warns():
    raw = _base()
    raw["nodes"][0].pop("v")
    raw["nodes"][0].pop("thermal_mass")
    raw["ventilation_branches"] = [
        {"key": "outside->room", "type": "fixed_flow", "vol": 0.01},
        {"key": "room->outside", "type": "fixed_flow", "vol": 0.01},
    ]
    issues = lint_raw_config(raw)
    assert any(i["code"] == "missing_room_capacity" for i in issues)
    cap = next(i for i in issues if i["code"] == "missing_room_capacity")
    assert cap["path"][:2] == ["nodes", 0]


def test_humidity_source_without_calc_x_warns():
    raw = _base()
    raw["humidity_source"] = [{"room": "room", "generation_rate": 1e-5}]
    issues = lint_raw_config(raw)
    assert any(i["code"] == "humidity_source_without_calc_x" for i in issues)


def test_aircon_missing_pre_temp_warns_on_inspect():
    raw = _base()
    raw["aircon"] = [{"key": "AC", "set": "room", "outside": "outside", "mode": "COOLING"}]
    issues = lint_raw_config(raw)
    missing = [i for i in issues if i["code"] == "aircon_missing_field" and i["path"][-1] == "pre_temp"]
    assert missing


def _codes_and_messages(raw):
    issues = lint_raw_config(raw)
    return {i["code"] for i in issues}, " ".join(i["message"] for i in issues)


def test_chain_key_is_read_as_connected_rooms():
    rooms = [{"key": k, "calc_t": True, "v": 30.0} for k in ("和室", "ホール")]
    raw = {
        "nodes": [{"key": "外部", "t": 5.0}, *rooms],
        "ventilation_branches": [
            {"key": "外部->和室->ホール||給気", "vol": 0.01},
            {"key": "ホール->外部", "vol": 0.01},
        ],
    }
    assert lint_raw_config(raw) == []


def test_chain_key_still_reports_real_imbalance():
    rooms = [{"key": k, "calc_t": True, "v": 30.0} for k in ("和室", "ホール")]
    raw = {
        "nodes": [{"key": "外部", "t": 5.0}, *rooms],
        "ventilation_branches": [{"key": "外部->和室->ホール", "vol": 0.01}],
    }
    issues = [i for i in lint_raw_config(raw) if i["code"] == "fixed_flow_imbalance"]
    # 和室は通過するだけなので釣り合い、行き止まりのホールと外部だけが残る。
    assert {i["message"].split("'")[1] for i in issues} == {"外部", "ホール"}
    assert ["nodes", 2] in [i["path"] for i in issues]


def test_surface_comment_and_open_end_are_not_part_of_node_name():
    raw = {
        "nodes": [{"key": "外部", "t": 5.0}, {"key": "室", "calc_t": True, "v": 30.0}],
        "ventilation_branches": [{"key": "->室", "vol": 0.0}],
        "surfaces": [{"key": "室->外部||南窓"}],
    }
    codes, message = _codes_and_messages(raw)
    assert "isolated_node" not in codes, message


def test_standard_house_fixed_ventilation_has_no_imbalance_warning():
    from vtsimnx.models import standard_house as h

    raw = {
        "nodes": [{"key": "外部", "t": 5.0}, *h.room_nodes(h.rooms["default"])],
        "ventilation_branches": h.ventilation["24h"],
    }
    codes, message = _codes_and_messages(raw)
    assert "fixed_flow_imbalance" not in codes, message


def test_compound_node_key_is_read_as_separate_rooms():
    raw = {
        "nodes": [{"key": "外部", "t": 5.0}, {"key": "室A && 室B||個室", "calc_t": True, "v": 30.0}],
        "ventilation_branches": [{"key": "外部->室A->室B->外部", "vol": 0.01}],
    }
    assert lint_raw_config(raw) == []


def test_compound_node_key_reports_only_the_room_with_a_problem():
    raw = {
        "nodes": [{"key": "外部", "t": 5.0}, {"key": "室A&&室B", "calc_t": True, "v": 30.0}],
        "thermal_branches": [{"key": "外部->室A", "conductance": 10.0}],
        "humidity_source": [{"room": "室A", "generation_rate": 1e-5}],
    }
    found = {i["code"]: i for i in lint_raw_config(raw)}
    assert set(found) == {"isolated_node", "humidity_source_without_calc_x"}
    assert "'室B'" in found["isolated_node"]["message"]
    assert found["isolated_node"]["path"] == ["nodes", 1, "key"]
