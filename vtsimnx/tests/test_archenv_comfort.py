import pytest

import vtsimnx as vt
from vtsimnx.archenv.comfort import _calc_C, _calc_R, _calc_RC


def test_calc_rc_components_consistency():
    r = _calc_R(1.0, 25.0, 20.0)
    c = _calc_C(1.0, 3.0, 25.0, 20.0)
    rc = _calc_RC(1.0, 3.0, 25.0, 20.0, 20.0)
    assert rc == pytest.approx(r + c)


def test_calc_pmv_and_ppd_return_float_for_valid_inputs():
    pmv = vt.calc_PMV(Met=1.0, W=0.0, Clo=1.0, t_a=20, h_a=50, t_r=20, v_a=0.2)
    ppd = vt.calc_PPD(Met=1.0, W=0.0, Clo=1.0, t_a=20, h_a=50, t_r=20, v_a=0.2)

    assert isinstance(pmv, float)
    assert isinstance(ppd, float)


@pytest.mark.parametrize(
    "kwargs, msg",
    [
        ({"Met": -0.1}, "Met"),
        ({"W": -0.1}, "W"),
        ({"Clo": -0.1}, "Clo"),
        ({"h_a": -1}, "h_a"),
        ({"h_a": 101}, "h_a"),
        ({"v_a": -0.1}, "v_a"),
    ],
)
def test_calc_pmv_rejects_invalid_inputs(kwargs, msg):
    base = dict(Met=1.0, W=0.0, Clo=1.0, t_a=20, h_a=50, t_r=20, v_a=0.2)
    base.update(kwargs)

    with pytest.raises(ValueError, match=msg):
        _ = vt.calc_PMV(**base)


@pytest.mark.parametrize(
    "args, expected",
    [
        ((1.0, 0, 1.8, 28, 60, 30, .6), 1.87568909897302),
        ((1.2, 0, 0, 26, 50, 26, 0), -0.8681858099175177),
    ],
)
def test_pmv_clothing_heat_balance(args, expected):
    # Independent bracketed root (Brent) of the existing heat-balance equation.
    assert vt.calc_PMV(*args) == pytest.approx(expected, abs=2e-6)
    from math import exp
    assert vt.calc_PPD(*args) == pytest.approx(
        100 - 95 * exp(-0.03353 * expected**4 - 0.2179 * expected**2), abs=1e-4
    )


@pytest.mark.parametrize("kwargs", [{"Met": float("nan")}, {"t_a": -273.0}, {"t_r": float("inf")}])
def test_pmv_rejects_nonphysical_temperature_or_nonfinite_input(kwargs):
    with pytest.raises(ValueError):
        vt.calc_PMV(**kwargs)
