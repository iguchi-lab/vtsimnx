import numpy as np
import pandas as pd
import pytest

from vtsimnx.archenv.ground import ground_temperature_by_depth
from vtsimnx.run_calc._index import _normalize_simulation_index_inplace


def normalized(index):
    cfg = {"simulation": {"index": index}}
    _normalize_simulation_index_inplace(cfg)
    return cfg["simulation"]["index"]


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_hourly_step_and_ground_temperature(unit):
    hours = np.arange("2025-01-01", "2025-01-04", dtype="M8[h]")
    idx = pd.DatetimeIndex(hours).as_unit(unit)
    expected = dict(start="2025-01-01 00:00:00", end="2025-01-03 23:00:00",
                    length=72, timestep=3600)
    assert normalized(idx) == normalized(hours) == expected

    def ground(times):
        return ground_temperature_by_depth(
            depth_m=1., t_out=pd.Series(np.linspace(0., 30., len(times)), index=times)
        )

    reference = ground(idx.as_unit("ns"))
    assert np.ptp(reference.to_numpy()) > 0
    np.testing.assert_array_equal(ground(idx), reference)


@pytest.mark.parametrize("freq", ["1500ms", "-1h"])
def test_invalid_step_is_not_rounded(freq):
    with pytest.raises(ValueError):
        normalized(pd.date_range("2025", periods=3, freq=freq))


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_timezone_preserves_local_clock(unit):
    index = pd.date_range("2026-01-01", periods=24, freq="h", tz="Asia/Tokyo").as_unit(unit)
    assert normalized(index) == normalized(index.tz_localize(None))
    assert normalized(index)["start"] == "2026-01-01 00:00:00"
    assert normalized(index)["end"] == "2026-01-01 23:00:00"


@pytest.mark.parametrize("start", ["2026-03-08", "2026-11-01"])
def test_clock_change_is_rejected(start):
    with pytest.raises(ValueError):
        normalized(pd.date_range(start, periods=6, freq="h", tz="America/New_York"))


def test_single_timestamp_requires_explicit_step():
    with pytest.raises(ValueError, match="positive timestep"):
        normalized(pd.date_range("2026-01-01", periods=1, freq="h"))
