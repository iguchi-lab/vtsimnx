import runpy
from pathlib import Path

import pytest

helpers = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/unmet_hours.py"))
unmet_hours = helpers["unmet_hours"]
hourly_operation = helpers["hourly_operation"]


def test_unmet_hours_exclude_threshold_and_keep_fan_and_latent_separate_from_idle():
    assert unmet_hours([-.2, .1, .11, .3, -.4], [0, 0, 5, 0, 0],
                       [0, 0, 0, 4, 0], [0, 0, 0, 0, 7]) == {
        "zero_power_and_load": [0], "power_or_load": [2, 3, 4]}


@pytest.mark.parametrize("power", [[], [1, 2], [float("nan")], [-1]])
def test_invalid_power_is_not_idle(power):
    with pytest.raises(ValueError):
        unmet_hours([.3], power, [0], [0])


def test_hourly_operation_uses_load_boundaries_inside_evaluation_period():
    data = ([-.2, .1, -.11, .3, -.4, .5], [0, 2, 5, 0, 0, 7],
            [1000, 0, 0, 0, 0, 100], [0, 0, 0, 0, 200, 0])
    assert hourly_operation(*data) == {
        "unmet_zero_power_and_load": [3],
        "unmet_power_only": [2],
        "unmet_with_load": [0, 4, 5],
        "load_starts": 1, "load_stops": 1,
        "sensible_kWh": 1.1, "latent_kWh": .2,
    }
    assert unmet_hours(*data) == {"zero_power_and_load": [3], "power_or_load": [0, 2, 4, 5]}


def test_operation_does_not_infer_start_from_first_sample():
    result = hourly_operation([.1], [100], [0], [200])
    assert result["load_starts"] == result["load_stops"] == 0
    assert result["unmet_with_load"] == []
    with pytest.raises(ValueError):
        hourly_operation([0], [0], [0], [float("nan")])
