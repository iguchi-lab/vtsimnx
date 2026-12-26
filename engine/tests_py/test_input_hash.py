"""The duplicate check compares series by value without serialising every number."""
import copy

import pytest

from app.jobs import compute_input_hash

SERIES = [0.1 * i for i in range(48)]


def payload():
    return {"config": {"nodes": [{"key": "a", "t": list(SERIES)}, {"key": "b", "t": 20.0}],
                       "aircon": [{"mode": ["COOLING"] * 48}]}, "debug": False}


def test_equal_inputs_have_equal_hashes():
    base = payload()
    before = copy.deepcopy(base)
    reordered = dict(reversed(list(payload().items())))
    assert compute_input_hash(base) == compute_input_hash(reordered)
    assert base == before


@pytest.mark.parametrize("change", [
    lambda c: c["nodes"][0]["t"].__setitem__(47, SERIES[47] + 1e-14),
    lambda c: c["nodes"][0]["t"].__setitem__(0, -0.0),
    lambda c: c["nodes"][0]["t"].append(1.0),
    lambda c: c["nodes"][1].__setitem__("t", list(SERIES)),
    lambda c: c["aircon"][0]["mode"].__setitem__(3, "OFF"),
])
def test_any_difference_changes_the_hash(change):
    other = payload()
    change(other["config"])
    assert compute_input_hash(other) != compute_input_hash(payload())
