"""Two reservoirs, no airflow. Check both the decay mode and total water."""
from math import exp

import pytest

from .conftest import requires_solver
from .helpers import read_series, run_from_raw


@pytest.mark.physics
@requires_solver
@pytest.mark.parametrize("dt", [3600, 900, 300, 60])
def test_moisture_time_constant(solver_workdir, dt):
    steps = 3600 // dt
    raw = {
        "simulation": {"index": {"start": "2025-01-01 00:00:00",
                                 "end": "2025-01-01 01:00:00", "length": steps, "timestep": dt}},
        "nodes": [
            {"key": "outside", "t": 25, "x": 0.005},
            {"key": "room", "t": 25, "v": 10, "x": 0.005, "moisture_capacity": 12,
             "moisture_capacity_unit": "kg/(kg/kg)", "moisture_time_constant_s": 3600},
        ],
        "ventilation_branches": [{"key": "outside->room", "vol": 0.0, "humidity_generation": 1e-5}],
        "thermal_branches": [],
    }
    result, root = run_from_raw(raw_config=raw, run_id=f"buffer_{dt}", tmp_base_dir=solver_workdir,
                                add_surface=False, add_capacity=False, add_moisture_capacity=True)
    air, material = [read_series(root, result, "humidity_x", k) for k in ("room", "room_mx")]
    # Equal 12 kg capacities. Difference decays at 2/tau, sum grows linearly.
    for i, (x, y) in enumerate(zip(air, material), 1):
        assert 12 * (x + y - 0.010) == pytest.approx(1e-5 * i * dt, abs=2e-8)
        assert x - y == pytest.approx(0.0015 * (1 - (1 + 2 / steps) ** -i), abs=2e-9)
    assert abs(air[-1] - material[-1] - 0.0015 * (1 - exp(-2))) < 0.00045 / steps
