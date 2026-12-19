"""Check attribution independently of actual CPU speed."""
import pytest

from tools.aircon_profile import summarize


def example():
    # Both units request a flow adjustment. A also requests supply humidity.
    off = [["A", False, False, "Off", "Off", 0], ["B", False, False, "Off", "Off", 0]]
    both = [["A", False, True, "Off", "Set", 12], ["B", False, True, "Off", "Set", 4]]
    final = [["A", True, True, "Set", "Set", 0], ["B", True, False, "Set", "Off", 0]]
    return {"metrics": {"solve_timesteps": 2, "aircon_profile": {
        "columns": ["step_1based", "outer", "exit", "reason_mask", "units", "pass_ms"],
        "unit_columns": ["key", "on_before", "on_after", "state_before", "state_after", "proposal_mask"],
        "rows": [[1, 1, "accepted", 0, off, 9], [2, 1, "flow", 12, both, 5],
                 [2, 2, "room_condensation", 0, final, 3], [2, 3, "accepted", 0, [final[0], off[1]], 4]],
        "omitted": 0,
    }}, "timestep_retry_diagnostics": {"events": [{"timestep": 2, "discarded_attempt_ms": 2}] }}


def test_shared_pass_and_retry_are_counted_once():
    data = example()
    out = summarize(data, skip=1, details=True)
    assert out["initial"] == {"count": 1, "ms": 5}
    assert out["recomputations"] == {
        "room_condensation": {"count": 1, "ms": 4},
        "flow": {"count": 1, "ms": 3},
        "discarded:heating_band": {"count": 1, "ms": 2},
    }
    assert len(out["events"][1]["actors"]) == 2
    assert out["events"][1]["mask"] == 12
    assert out["accepted_switches"] == {"A": {"start": 1}}
    assert out["trial_switches"] == {"A": 1, "B": 2}
    assert sum(g["ms"] for g in out["groups"]) == 9


@pytest.mark.parametrize("failure", ["rows", "retries", "gap", "last", "time"])
def test_reject_partial_measurement(failure):
    data = example()
    profile = data["metrics"]["aircon_profile"]
    if failure == "rows":
        profile["omitted"] = 1
    elif failure == "retries":
        data["timestep_retry_diagnostics"]["omitted_event_count"] = 1
    elif failure == "gap":
        profile["rows"].pop(2)
    elif failure == "last":
        profile["rows"].pop()
    else:
        profile["rows"][1][-1] = float("nan")
    with pytest.raises(ValueError):
        summarize(data)
