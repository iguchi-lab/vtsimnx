"""Shared series in raw_config expand to the same input as repeated arrays."""
import json

import pytest
from pydantic import ValidationError

from app.schemas import series_refs
from app.schemas.config import prepare_raw_config
from app.schemas.request import SimulationRequest
from vtsimnx.run_calc._series_refs import SERIES_REF_KEY, share_repeated_series

HOURS = 24
OUTDOOR = [0.1 * i for i in range(HOURS)]
SOLAR = [-0.0] + [10.0 / (i + 3) for i in range(HOURS - 1)]


def raw():
    return {
        "simulation": {"index": {"start": "2026-01-01", "end": "2026-01-01 23:00:00",
                                 "timestep": 3600, "length": HOURS}},
        "nodes": [{"key": "outside", "t": list(OUTDOOR)}, {"key": "ground", "t": list(OUTDOOR)},
                  {"key": "room", "t": 20.0, "calc_t": True, "v": 30.0}],
        "surfaces": [{"key": f"wall{i}", "part": "wall", "u_value": 1.0, "area": 5.0 + i,
                      "solar": list(SOLAR)} for i in range(3)],
        "heat_source": [{"key": "tv", "room": "room", "generation_rate": [1.0 * i for i in range(HOURS)]}],
    }


def test_client_form_restores_the_same_config():
    original = raw()
    before = json.dumps(original)
    shared = share_repeated_series(original)
    assert json.dumps(original) == before
    assert len(shared["series"]) == 2
    assert [s["solar"] for s in shared["surfaces"]] == [{SERIES_REF_KEY: "s1"}] * 3
    assert shared["heat_source"] == original["heat_source"]  # used once: left in place
    restored = series_refs.resolve_series_refs(json.loads(json.dumps(shared)))
    assert json.dumps(restored) == before  # includes the sign of zero


def test_requests_with_and_without_refs_are_equal():
    plain, *_ = prepare_raw_config(SimulationRequest(config=raw()).config)
    shared, warnings, _ = prepare_raw_config(SimulationRequest(config=share_repeated_series(raw())).config,
                                             unknown_keys="error")
    assert shared == plain
    assert warnings == []
    walls = shared["surfaces"]
    assert walls[0]["solar"] is not walls[1]["solar"]  # a later edit must not reach other walls


def test_nothing_to_share():
    config = raw()
    config["nodes"] = config["nodes"][1:]
    config["surfaces"] = config["surfaces"][:1]
    assert share_repeated_series(config) is None
    # A config that already names its series is sent as written.
    assert share_repeated_series({"series": {"a": OUTDOOR}, "x": OUTDOOR, "y": list(OUTDOOR)}) is None


@pytest.mark.parametrize("series, ref, message", [
    ({"a": OUTDOOR}, "b", "nodes[0].t: series に 'b' がありません"),
    ({"a": OUTDOOR}, 0, "series に 0 がありません"),
    ({"a": 1.0}, "a", "{名前: 配列}"),
    ([OUTDOOR], "a", "{名前: 配列}"),
])
def test_invalid_refs_are_rejected(series, ref, message):
    config = raw()
    config["series"] = series
    config["nodes"][0]["t"] = {SERIES_REF_KEY: ref}
    with pytest.raises(ValidationError) as error:
        SimulationRequest(config=config)
    assert message in str(error.value)


def test_expanded_size_is_limited(monkeypatch):
    monkeypatch.setattr(series_refs, "MAX_EXPANDED_VALUES", 4 * HOURS)
    with pytest.raises(ValueError, match="上限"):
        series_refs.resolve_series_refs(share_repeated_series(raw()))
