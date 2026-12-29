import pandas as pd
import pytest

import vtsimnx as vt


@pytest.mark.parametrize("direction,windward,leeward", [(4,"E","W"), (8,"S","N"), (12,"W","E"), (16,"N","S")])
def test_wind_pressure_respects_signed_external_coefficients(direction, windward, leeward):
    idx = pd.date_range("2026-01-01", periods=1, freq="h")
    _, pressure = vt.make_wind(pd.Series([direction], idx), pd.Series([2.0], idx))
    assert pressure[windward].iloc[0] > 0
    assert pressure[leeward].iloc[0] < 0
    assert pressure[leeward].iloc[0] / pressure[windward].iloc[0] == pytest.approx(-0.55 / 0.7)


def test_make_wind_basic_output_shapes():
    idx = pd.date_range("2026-01-01 00:00:00", periods=3, freq="1h")
    d = pd.Series([0, 4, 8], index=idx)  # 無風, E, S
    s = pd.Series([0.0, 2.0, 3.0], index=idx)

    df, wp = vt.make_wind(d, s)

    assert list(wp.keys()) == ["E", "S", "W", "N", "H"]
    assert df.index.equals(idx)
    assert wp["E"].index.equals(idx)
    assert wp["H"].index.equals(idx)
    assert (df["wind_pressure_h"] <= 0.0).all()


def test_make_wind_rejects_negative_speed():
    idx = pd.date_range("2026-01-01 00:00:00", periods=2, freq="1h")
    d = pd.Series([1, 2], index=idx)
    s = pd.Series([1.0, -0.1], index=idx)

    with pytest.raises(ValueError, match="風速 s"):
        _ = vt.make_wind(d, s)


def test_make_wind_rejects_out_of_range_direction():
    idx = pd.date_range("2026-01-01 00:00:00", periods=2, freq="1h")
    d = pd.Series([0, 17], index=idx)
    s = pd.Series([1.0, 2.0], index=idx)

    with pytest.raises(ValueError, match="0..16"):
        _ = vt.make_wind(d, s)


def test_make_wind_requires_aligned_index():
    idx1 = pd.date_range("2026-01-01 00:00:00", periods=2, freq="1h")
    idx2 = pd.date_range("2026-01-02 00:00:00", periods=2, freq="1h")
    d = pd.Series([1, 2], index=idx1)
    s = pd.Series([1.0, 2.0], index=idx2)

    with pytest.raises(ValueError, match="index"):
        _ = vt.make_wind(d, s)


def test_zero_positive_speed_warns_once_preserving_horizontal_pressure():
    idx = pd.date_range("2026-01-01", periods=4, freq="h")
    direction = pd.Series([0, 4, 0, 0], idx)
    speed = pd.Series([2.0, 3.0, 4.0, 0.0], idx)
    with pytest.warns(RuntimeWarning, match=r"風向0・正の風速が 2 件.*最大風速 4 m/s") as warnings:
        df, pressure = vt.make_wind(direction, speed, air_density_kg_m3=1.2)
    assert len(warnings) == 1
    for face in "ESWN":
        assert pressure[face].iloc[[0, 2, 3]].tolist() == [0.0] * 3
        assert df[f"wind_speed_{face.lower()}"].iloc[[0, 2, 3]].tolist() == [0.0] * 3
    assert pressure["E"].iloc[1] == pytest.approx(0.6 * 0.7 * 9)
    assert pressure["H"].tolist() == pytest.approx([0.6 * -0.90 * v**2 for v in speed])
    assert direction.tolist() == [0, 4, 0, 0]


def test_zero_as_north_requires_explicit_convention():
    idx = pd.date_range("2026-01-01", periods=2, freq="h")
    direction = pd.Series([0, 0], idx)
    speed = pd.Series([3.0, 0.0], idx)
    with pytest.warns(RuntimeWarning, match="北（16）"):
        _, actual = vt.make_wind(direction, speed, zero_is_north=True)
    _, expected = vt.make_wind(pd.Series([16, 0], idx), speed)
    for face in actual:
        pd.testing.assert_series_equal(actual[face], expected[face])
