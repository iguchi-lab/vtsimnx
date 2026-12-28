import pytest

from app.aircon_validation import validate_aircon_spec
from tools.generate_aircon_rules import HEADER, render


def test_aircon_rules_are_current():
    assert HEADER.read_text(encoding="utf-8") == render(), "Run python tools/generate_aircon_rules.py"


def test_fan_only_does_not_require_compressor_ratings():
    spec = {"V_inner": {"heating": {"dsgn": 1.0}}, "P_fan": {"heating": {"rtd": 0.0}}}
    node = {"model": "DUCT_CENTRAL", "mode": "OFF", "vol_zero": 0.1, "ac_spec": spec}
    validate_aircon_spec(node)
    spec["V_inner"]["heating"]["dsgn"] = 0.0
    with pytest.raises(ValueError, match="OFF ventilation"):
        validate_aircon_spec(node)


@pytest.mark.parametrize("group,key,value", [
    ("Q", "min", 2), ("Q", "mid", 3), ("P_fan", "rtd", 1), ("V_inner", "mid", 0),
])
def test_strict_rating_boundaries(group, key, value):
    values = {"Q": {"min": 0, "mid": 2, "rtd": 3}, "P": {"rtd": 1},
              "P_fan": {"rtd": 0}, "V_inner": {"mid": 1, "rtd": 2, "dsgn": 3}}
    spec = {k: {"cooling": v} for k, v in values.items()}
    node = {"model": "DUCT_CENTRAL", "mode": "COOLING", "ac_spec": spec}
    validate_aircon_spec(node)
    values[group][key] = value
    with pytest.raises(ValueError):
        validate_aircon_spec(node)
