import numpy as np
import pandas as pd

import pytest

from vtsimnx.archenv.solar_separation import (
    MAX_ATMOSPHERIC_TRANSMITTANCE,
    SEPARATION_MODELS,
    Ib,
    Id,
    extraterrestrial_normal,
    sep_direct_diffuse,
    split_global_irradiance,
)


def _legacy_id(ig, kt):
    out = np.zeros(len(kt), dtype="float64")
    for i, k in enumerate(kt):
        if k <= 0.22:
            out[i] = ig[i] * (1 - 0.09 * k)
        elif (0.22 < k) and (k <= 0.80):
            out[i] = ig[i] * (
                0.9511
                - 0.1604 * k
                + 4.388 * (k ** 2)
                - 16.638 * (k ** 3)
                + 12.336 * (k ** 4)
            )
        elif 0.80 < k:
            # Erbs (1982) / EA 気象データ解説書 式 (8.27)
            out[i] = 0.165 * ig[i]
    return out


def _legacy_ib(ig, id_, alt, min_alt_deg=0.0):
    out = np.zeros(len(id_), dtype="float64")
    for i, idv in enumerate(id_):
        alt_i = float(alt[i])
        if alt_i <= float(min_alt_deg):
            out[i] = 0.0
            continue
        s = np.sin(np.radians(alt_i))
        if s <= 0.0:
            out[i] = 0.0
            continue
        out[i] = (ig[i] - idv) / s
        if (alt_i < 10.0) and (out[i] > ig[i]):
            out[i] = ig[i]
    return out


def test_id_vectorized_matches_legacy():
    ig = np.array([0.0, 100.0, 200.0, 300.0, 400.0], dtype="float64")
    kt = np.array([0.0, 0.22, 0.5, 0.8, 1.1], dtype="float64")

    got = Id(ig, kt)
    exp = _legacy_id(ig, kt)

    assert np.allclose(got, exp)


def test_ib_vectorized_matches_legacy():
    ig = np.array([0.0, 50.0, 100.0, 150.0, 200.0], dtype="float64")
    id_ = np.array([0.0, 20.0, 50.0, 80.0, 100.0], dtype="float64")
    alt = np.array([-1.0, 0.0, 5.0, 15.0, 45.0], dtype="float64")

    got = Ib(ig, id_, alt, min_alt_deg=0.0)
    exp = _legacy_ib(ig, id_, alt, min_alt_deg=0.0)

    assert np.allclose(got, exp)


def test_sep_direct_diffuse_basic_shape_and_columns():
    idx = pd.date_range("2026-01-01 00:00:00", periods=4, freq="1h")
    s_ig = pd.Series([0.0, 100.0, 200.0, 300.0], index=idx)
    s_hs = pd.Series([-5.0, 0.0, 10.0, 30.0], index=idx)

    df = sep_direct_diffuse(s_ig, s_hs)

    assert df.index.equals(idx)
    assert {"ghi", "solar_altitude_deg", "clearness_index_kt", "dhi", "dni"}.issubset(
        set(df.columns)
    )


def test_erbs_is_continuous_at_kt_080():
    # 式 (8.26) の多項式は Kt = 0.8 で 0.165 になり、式 (8.27) とつながる。
    below = Id(np.array([1.0]), np.array([0.8]))[0]
    above = Id(np.array([1.0]), np.array([0.8 + 1e-9]))[0]
    assert below == pytest.approx(0.165, abs=5e-4)
    assert above == pytest.approx(0.165)


def _random_inputs(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    alt = rng.uniform(-5.0, 85.0, n)
    doy = rng.integers(1, 366, n).astype(float)
    i0 = extraterrestrial_normal(doy)
    s = np.sin(np.radians(np.maximum(alt, 3.0)))
    ghi = np.where(alt > 0.0, rng.uniform(0.0, 1.05, n) * i0 * s, rng.uniform(0.0, 5.0, n))
    return ghi, alt, doy, i0, s


@pytest.mark.parametrize("model", SEPARATION_MODELS)
def test_all_models_keep_energy_balance_and_bounds(model):
    ghi, alt, doy, i0, s = _random_inputs()
    out = split_global_irradiance(ghi, alt, doy, model=model, dew_point_c=np.full(len(ghi), 15.0))
    dni, dhi = out["dni"], out["dhi"]
    day = alt > 0.0
    # 式 (8.16): IG = Ib sin h + Id（計算上の太陽高度は 3° 以上）
    assert np.allclose(dni * s * day + dhi, ghi, atol=1e-9)
    assert (dni >= 0.0).all() and (dhi >= -1e-12).all()
    assert (dni <= i0 + 1e-9).all()
    # 太陽高度 0° 以下は全天日射量をすべて天空日射量とする
    assert (dni[~day] == 0.0).all()
    assert np.allclose(dhi[~day], ghi[~day])


def test_erbs_matches_ea_equations():
    doy = np.array([80.0, 80.0, 80.0])
    alt = np.array([40.0, 40.0, 40.0])
    i0 = extraterrestrial_normal(doy)
    s = np.sin(np.radians(alt))
    kt = np.array([0.1, 0.5, 0.9])
    out = split_global_irradiance(kt * i0 * s, alt, doy, model="erbs")
    frac = out["dhi"] / (kt * i0 * s)
    poly = 0.9511 - 0.1604 * 0.5 + 4.388 * 0.5**2 - 16.638 * 0.5**3 + 12.336 * 0.5**4
    assert frac == pytest.approx([1 - 0.09 * 0.1, poly, 0.165])
    assert out["kt"] == pytest.approx(kt)


def test_udagawa_matches_ea_equations():
    doy, alt = np.array([172.0, 172.0]), np.array([60.0, 60.0])
    i0 = extraterrestrial_normal(doy)[0]
    s = np.sin(np.radians(60.0))
    kc = (0.5163 + 0.333 * s + 0.00803 * s**2) * i0 * s
    ghi = np.array([0.5 * kc, 1.05 * kc])
    out = split_global_irradiance(ghi, alt, doy, model="udagawa")
    kt = ghi / (i0 * s)
    expected = [
        i0 * (2.277 - 1.258 * s + 0.2396 * s**2) * kt[0] ** 3,
        i0 * (-0.43 + 1.43 * kt[1]),
    ]
    assert out["dni"] == pytest.approx(expected)


@pytest.mark.parametrize("model", ["nagata", "watanabe"])
def test_bouguer_models_solve_transmittance(model):
    doy = np.full(3, 200.0)
    alt = np.array([50.0, 50.0, 50.0])
    i0 = extraterrestrial_normal(doy)[0]
    s = np.sin(np.radians(50.0))
    ghi = np.array([0.45, 0.65, 0.98]) * i0 * s
    out = split_global_irradiance(ghi, alt, doy, model=model)
    p = (out["dni"] / i0) ** s  # 式 (8.43) を P について解く
    assert 0.0 < p[0] < p[1] <= MAX_ATMOSPHERIC_TRANSMITTANCE + 1e-12
    # 大気透過率の上限: 晴天指数 0.98 では P = 0.85 に止める
    assert p[2] == pytest.approx(MAX_ATMOSPHERIC_TRANSMITTANCE)


def test_nagata_gives_no_beam_below_clear_sky_diffuse():
    # Nagata は快晴を前提とした式で、晴天の天空日射量（P = 0）より全天日射量が
    # 小さいときは P = 0、すべて天空日射量になる。
    doy, alt = np.array([200.0]), np.array([50.0])
    i0 = extraterrestrial_normal(doy)[0]
    s = np.sin(np.radians(50.0))
    out = split_global_irradiance([0.30 * i0 * s], alt, doy, model="nagata")
    assert out["dni"][0] == 0.0


def test_perez_uses_dew_point_and_stability():
    idx = pd.date_range("2026-08-01 09:00", periods=4, freq="1h")
    ghi = pd.Series([450.0, 700.0, 300.0, 650.0], index=idx)
    alt = pd.Series([45.0, 55.0, 62.0, 64.0], index=idx)
    dry = sep_direct_diffuse(ghi, alt, model="perez", dew_point=pd.Series(-5.0, index=idx))
    humid = sep_direct_diffuse(ghi, alt, model="perez", dew_point=pd.Series(25.0, index=idx))
    no_dew = sep_direct_diffuse(ghi, alt, model="perez")
    steady = sep_direct_diffuse(ghi, alt, model="perez", use_delta_kt_prime=False)
    assert not np.allclose(dry["dni"], humid["dni"])
    assert not np.allclose(no_dew["dni"], steady["dni"])
    assert (no_dew["dni"] > 0.0).all()


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="未対応"):
        split_global_irradiance([100.0], [30.0], [1.0], model="liu_jordan")
