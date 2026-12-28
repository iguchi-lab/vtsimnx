"""C++ archenv と同じ代表点での突き合わせ（test_archenv_parity.cpp と同一表）。

湿り空気・密度・カビ指数は数値一致。PMV/PPD は反復差を 2e-3 / 5e-3 以内とし、
ISO 系の例で小数第2位（PMV -0.75）・整数（PPD 17）が揃うことを見る。
"""
from __future__ import annotations

import pytest

from vtsimnx.archenv import (
    air_density,
    calc_PMV,
    calc_PPD,
    calc_fungal_index,
    humidity_ratio_from_rh,
    saturation_vapor_pressure_pa,
)


PSAT_CASES = [
    (-20.0, 103.15081947117785, 1e-9),
    (0.0, 610.6608394771395, 1e-9),
    (20.0, 2336.9837880978184, 1e-9),
    (100.0, 101324.6, 1e-7),
]


@pytest.mark.parametrize("t_c, expected, tol", PSAT_CASES)
def test_saturation_vapor_pressure_parity(t_c, expected, tol):
    assert saturation_vapor_pressure_pa(t_c) == pytest.approx(expected, rel=tol, abs=tol)


def test_absolute_humidity_density_fungal_parity():
    assert humidity_ratio_from_rh(27.0, 50.0) == pytest.approx(0.011136376042421743, rel=1e-12)
    assert air_density(20.0) == pytest.approx(1.2040973427229398, rel=1e-12)
    assert calc_fungal_index(90.0, 25.0) == pytest.approx(124.16232320962811, rel=1e-9)


def test_pmv_ppd_parity_band():
    pmv = calc_PMV(1.2, 0.0, 0.5, 22.0, 60.0, 22.0, 0.1)
    ppd = calc_PPD(1.2, 0.0, 0.5, 22.0, 60.0, 22.0, 0.1)
    # C++ 実測との差バンド（CI の C++ テストと同じ閾値）
    assert pmv == pytest.approx(-0.7502349703665195, abs=2e-3)
    assert ppd == pytest.approx(16.85309969180379, abs=5e-3)
    assert round(pmv, 2) == -0.75
    assert round(ppd) == 17


def test_saturation_pressure_continuous_at_freezing():
    left, zero, right = saturation_vapor_pressure_pa([-1e-8, 0., 1e-8])
    assert left < zero < right
    assert right - left < 1.1e-6


@pytest.mark.parametrize("met,work,expected", [(0.7, 0., -4.025845), (1.2, 20., -1.732241)])
def test_pmv_no_negative_sweating(met, work, expected):
    assert calc_PMV(met, work, .5, 22., 60., 22., .1) == pytest.approx(expected, abs=1e-4)
