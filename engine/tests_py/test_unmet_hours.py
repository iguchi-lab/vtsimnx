import runpy
from pathlib import Path

import pytest

unmet_hours = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                                 "scripts/unmet_hours.py"))["unmet_hours"]


def test_unmet_hours_exclude_threshold_and_keep_fan_and_latent_separate_from_idle():
    assert unmet_hours([-.2, .1, .11, .3, -.4], [0, 0, 5, 0, 0],
                       [0, 0, 0, 4, 0], [0, 0, 0, 0, 7]) == {
        "zero_power_and_load": [0], "power_or_load": [2, 3, 4]}


@pytest.mark.parametrize("power", [[], [1, 2], [float("nan")], [-1]])
def test_invalid_power_is_not_idle(power):
    with pytest.raises(ValueError):
        unmet_hours([.3], power, [0], [0])
