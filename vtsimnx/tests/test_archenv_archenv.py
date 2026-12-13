import numpy as np
import pytest

from vtsimnx.archenv import (
    MJ_to_Wh,
    to_kelvin,
    T_dash,
    Wh_to_MJ,
    capa_air,
    vapor_pressure_from_rh_pa,
    log10_saturation_vapor_pressure_hpa,
    vapor_pressure_from_humidity_ratio_gpkg_pa,
    air_density,
    latent_enthalpy_kjkg,
    sensible_enthalpy_kjkg,
    total_enthalpy_kjkg,
    saturation_vapor_pressure_pa,
    humidity_ratio_from_rh,
)


def test_unit_conversions_are_inverse():
    vals = np.array([0.0, 1.0, 100.0, 1234.5], dtype="float64")
    assert np.allclose(MJ_to_Wh(Wh_to_MJ(vals)), vals)


def test_basic_thermo_helpers_return_finite_values():
    t = np.array([0.0, 20.0, 30.0], dtype="float64")
    h = np.array([40.0, 50.0, 60.0], dtype="float64")

    assert np.all(np.isfinite(air_density(t)))
    assert np.all(np.isfinite(to_kelvin(t)))
    assert np.all(np.isfinite(T_dash(t)))
    assert np.all(np.isfinite(log10_saturation_vapor_pressure_hpa(t)))
    assert np.all(np.isfinite(saturation_vapor_pressure_pa(t)))
    assert np.all(np.isfinite(vapor_pressure_from_rh_pa(t, h)))
    assert np.all(np.isfinite(humidity_ratio_from_rh(t, h)))
    assert np.all(np.isfinite(sensible_enthalpy_kjkg(t)))
    assert np.all(np.isfinite(latent_enthalpy_kjkg(t, h)))
    assert np.all(np.isfinite(total_enthalpy_kjkg(t, h)))


def test_enthalpy_relation_holds():
    t = 25.0
    h = 50.0
    assert total_enthalpy_kjkg(t, h) == sensible_enthalpy_kjkg(t) + latent_enthalpy_kjkg(t, h)


def test_capa_air_and_f_from_x_scalar():
    assert capa_air(1.0) > 0.0
    assert vapor_pressure_from_humidity_ratio_gpkg_pa(0.0) == 0.0
    # density via air_density(20)
    expected = 1.0 * 1.005 * air_density(20.0) * 1000.0
    assert capa_air(1.0) == pytest.approx(expected)


def test_air_density_matches_cpp_ideal_gas():
    # C++: STANDARD_ATMOSPHERIC_PRESSURE / (GAS_CONSTANT_DRY_AIR * T)
    assert air_density(20.0) == pytest.approx(101325.0 / (287.055 * 293.15), rel=0, abs=1e-12)
    # 旧近似 353.25/T とは一致しない（C++ に揃えた）
    assert air_density(20.0) != pytest.approx(353.25 / 293.15, rel=0, abs=1e-6)


def test_saturation_vapor_pressure_uses_ice_below_freezing():
    # Goff–Gratch over ice at −20 °C ≈ 103 Pa（水面なら ≈ 125 Pa）
    assert saturation_vapor_pressure_pa(-20.0) == pytest.approx(103.07, rel=1e-3)
    assert saturation_vapor_pressure_pa(20.0) == pytest.approx(2339.0, rel=1e-2)
    arr = saturation_vapor_pressure_pa(np.array([-20.0, 20.0]))
    assert arr[0] == pytest.approx(103.07, rel=1e-3)
    assert arr[1] == pytest.approx(2339.0, rel=1e-2)


def test_fungal_index_percent_matches_fraction_compat():
    from vtsimnx.archenv import calc_fungal_index
    import warnings

    fi_pct = calc_fungal_index(90.0, 25.0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fi_frac = calc_fungal_index(0.9, 25.0)
    assert any(issubclass(x.category, DeprecationWarning) for x in w)
    assert fi_pct == pytest.approx(fi_frac)
