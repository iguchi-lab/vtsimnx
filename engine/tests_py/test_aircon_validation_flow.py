"""Public builder validation preserves error ordering, warnings and normalized schedules."""
import pytest

from app.builder.validate_aircon import validate_aircon_node


def validate(node, *, humidity=True):
    errors, warnings, details = [], [], []
    skip = validate_aircon_node(
        node,
        sim_config={"index": {"length": 3}, "calc_flag": {"x": humidity}},
        node_config=[{"key": "room", "calc_x": True, "calc_t": True}],
        errors=errors, warnings=warnings, warning_details=details,
    )
    return skip, errors, warnings, details


def test_dual_setpoint_stops_before_spec_validation():
    node = {"key": "AC", "heating_setpoint": 27., "cooling_setpoint": 20.,
            "mode": "AUTO", "ac_spec": {"latent_method": "invalid"}}
    assert validate(node) == (True, ["AC: require finite heating_setpoint < cooling_setpoint"], [], [])
    node.update(heating_setpoint=20., cooling_setpoint=27., ac_spec={})
    assert validate(node) == (False, [], [], [])
    assert node["mode"] == ["AUTO"] * 3 and "pre_temp" not in node


@pytest.mark.parametrize("control", ["humidity_priority", "temperature_humidity", "ideal_room_load"])
def test_humidity_schedule_and_control_warnings(control):
    node = {"key": "AC", "set_node": "room", "control_mode": control,
            "mode": ["OFF", "COOLING", "HEATING"], "pre_temp": [None, 27., 20.],
            "pre_rh": [None, None, None], "max_overcooling": 2.,
            "ac_spec": {"latent_method": "rh100"}}
    skip, errors, warnings, details = validate(node)
    assert not skip
    assert node["pre_temp"] == [20., 27., 20.]
    assert errors == ["ノード AC: 冷房時の湿度制御/ideal_room_load には有効な pre_rh が必要です"]
    field = {"humidity_priority": None, "temperature_humidity": "max_overcooling",
             "ideal_room_load": "latent_method"}[control]
    if field is None:
        assert warnings == details == []
    else:
        assert len(warnings) == 1
        assert details == [{"code": "ignored_control_option", "message": warnings[0],
                            "field": field, "context": "node AC"}]


def test_duct_spec_precedes_control_errors():
    node = {"key": "AC", "model": "DUCT_CENTRAL", "mode": "COOLING",
            "control_mode": "humidity_priority", "pre_temp": 27., "set_node": "absent"}
    assert validate(node, humidity=False) == (
        False, ["ノード AC: DUCT_CENTRAL requires valid ac_spec.Q.cooling.min",
                "ノード AC: 湿度制御には calc_flag.x=true が必要です",
                "ノード AC: 湿度制御には pre_rh が必要です",
                "ノード AC: 設定対象室は calc_x=true, calc_t=true が必要です"], [], [],
    )
