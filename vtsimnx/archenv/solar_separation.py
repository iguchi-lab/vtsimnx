"""直散分離（水平面全天日射量 → 法線面直達日射量・水平面天空日射量）。列名は英語キー。

モデルと共通条件は「拡張アメダス気象データ」解説書 8.2.1 の SplitG に合わせる。

- モデル: Erbs（既定）, Udagawa, Nagata, Watanabe, Perez（DIRINT）
- 共通条件:
  - 太陽定数 1367 W/m²（WMO CIMO-VIII, 1981）
  - 法線面大気外日射量は太陽・地球間距離で補正する
  - 太陽高度が 3° 未満の時刻は 3° として計算する
  - Nagata・Watanabe の大気透過率 P は 0.85 以下とする

入出力の日射量は W/m²（時間平均）。各式は大気外日射量との比で書かれているので、
解説書の MJ/(m² h) と単位をそろえる必要はない。

分離後は IG = Ib sin h + Id（式 8.16）を常に満たすよう、Ib・Id を 0 以上、
Ib を法線面大気外日射量以下に収める。
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import columns as C
from ._dirint_coeffs import DIRINT_COEFFS
from .archenv import Solar_I, Wh_to_MJ

SOLAR_CONSTANT_W = 1367.0
"""太陽定数 [W/m²]。WMO CIMO-VIII (1981) の勧告値で、EA 気象データ SplitG と同じ。"""

MIN_CALC_ALTITUDE_DEG = 3.0
"""直散分離の計算に使う太陽高度の下限 [deg]（SplitG）。"""

MAX_ATMOSPHERIC_TRANSMITTANCE = 0.85
"""Nagata・Watanabe で使う大気透過率 P の上限（SplitG）。"""

SEPARATION_MODELS = ("erbs", "udagawa", "nagata", "watanabe", "perez")

_P_BISECTION_ITERATIONS = 60
_PEREZ_MAX_AIRMASS = 12.0  # pvlib の disc と同じ頭打ち（GH 450）
_DIRINT_TABLE = np.asarray(DIRINT_COEFFS, dtype="float64")  # (6, 6, 7, 5)


# ---------------------------------------------------------------------------
# 旧 API（MJ/(m² h) 単位。sep_direct_diffuse は使わない）
# ---------------------------------------------------------------------------


def Kt(IG: Any, alt: Any) -> Any:
    """晴天指数 Kt。IG [MJ/m2], alt [deg]。旧 API（太陽定数 Solar_I、距離補正なし）。"""
    return IG / (Wh_to_MJ(Solar_I) * np.sin(np.radians(alt)))


def _as_array(x: Any) -> np.ndarray:
    if hasattr(x, "to_numpy"):
        return x.to_numpy()
    return np.asarray(x)


def Id(IG: Any, kt: Any) -> np.ndarray:
    """水平面天空日射量の推定（Erbs）。IG/kt は配列。旧 API。"""
    IG_arr = np.atleast_1d(_as_array(IG)).astype("float64")
    kt_arr = np.atleast_1d(_as_array(kt)).astype("float64")
    return IG_arr * _erbs_diffuse_fraction(kt_arr)


def Ib(IG: Any, Id_val: Any, alt: Any, min_alt_deg: float = 0.0) -> np.ndarray:
    """法線面直達日射量の推定。旧 API。"""
    IG_arr = _as_array(IG)
    Id_arr = _as_array(Id_val)
    alt_arr = _as_array(alt)
    s_Ib = np.zeros(len(Id_arr), dtype="float64")
    sin_alt = np.sin(np.radians(alt_arr))
    valid = (alt_arr > float(min_alt_deg)) & (sin_alt > 0.0)
    s_Ib[valid] = (IG_arr[valid] - Id_arr[valid]) / sin_alt[valid]
    cap = valid & (alt_arr < 10.0) & (s_Ib > IG_arr)
    s_Ib[cap] = IG_arr[cap]
    return s_Ib


# ---------------------------------------------------------------------------
# 共通
# ---------------------------------------------------------------------------


def extraterrestrial_normal(day_of_year: Any, solar_constant: float = SOLAR_CONSTANT_W) -> np.ndarray:
    """法線面大気外日射量 I0 [W/m²]。距離補正は 1 + 0.033 cos(2π n / 365)。"""
    n = np.asarray(day_of_year, dtype="float64")
    return float(solar_constant) * (1.0 + 0.033 * np.cos(2.0 * np.pi * n / 365.0))


def _erbs_diffuse_fraction(kt: np.ndarray) -> np.ndarray:
    """Erbs (1982) の Id/IG。解説書 式 (8.25)〜(8.27)。Kt = 0.8 で連続。"""
    kt = np.asarray(kt, dtype="float64")
    poly = 0.9511 + kt * (-0.1604 + kt * (4.388 + kt * (-16.638 + 12.336 * kt)))
    return np.where(kt <= 0.22, 1.0 - 0.09 * kt, np.where(kt <= 0.80, poly, 0.165))


def _bisect_transmittance(residual, n: int) -> np.ndarray:
    """residual(P) = 0 となる P を [0, 0.85] で二分法により求める（配列ごと）。

    residual(0) > 0（全天日射量が晴天の天空日射量より小さい）なら P = 0、
    residual(0.85) < 0（上限でも足りない）なら P = 0.85 とする。
    """
    lo = np.zeros(n)
    hi = np.full(n, MAX_ATMOSPHERIC_TRANSMITTANCE)
    r_lo = residual(lo)
    r_hi = residual(hi)
    for _ in range(_P_BISECTION_ITERATIONS):
        mid = 0.5 * (lo + hi)
        r_mid = residual(mid)
        go_up = (r_mid < 0.0) == (r_lo < 0.0)
        lo = np.where(go_up, mid, lo)
        r_lo = np.where(go_up, r_mid, r_lo)
        hi = np.where(go_up, hi, mid)
    p = 0.5 * (lo + hi)
    p = np.where(residual(np.zeros(n)) >= 0.0, 0.0, p)
    p = np.where(r_hi <= 0.0, MAX_ATMOSPHERIC_TRANSMITTANCE, p)
    return p


# ---------------------------------------------------------------------------
# 各モデル（day 時刻の配列だけを受け取る）。戻り値は (Ib, Id) のどちらか一方。
# ---------------------------------------------------------------------------


def _erbs(ig, i0, s, kt, **_):
    return None, ig * _erbs_diffuse_fraction(kt)


def _udagawa(ig, i0, s, kt, **_):
    kc = (0.5163 + 0.333 * s + 0.00803 * s**2) * i0 * s  # 式 (8.20)
    cloudy = i0 * (2.277 - 1.258 * s + 0.2396 * s**2) * kt**3  # 式 (8.22)
    clear = i0 * (-0.43 + 1.43 * kt)  # 式 (8.23)
    return np.where(ig < kc, cloudy, clear), None


def _nagata_diffuse(i0, s, p):
    """Nagata (1975) の水平面天空日射量。式 (8.19)。"""
    return i0 * s * (1.0 - p ** (1.0 / s)) * (0.66 - 0.32 * s) * (0.5 + (0.4 - 0.3 * p) * s)


def _watanabe_diffuse(i0, s, p):
    """Watanabe (1983) の水平面天空日射量。式 (8.28)・(8.29)。"""
    q = (0.8672 + 0.7505 * s) * p ** (0.421 / s) * (1.0 - p ** (1.0 / s)) ** 2.277
    return i0 * s * q / (1.0 + q)


def _bouguer_split(diffuse_fn):
    """Bouguer 式 (8.43) と天空日射量モデルを式 (8.44) で連立して P を求める。"""

    def model(ig, i0, s, kt, **_):
        def residual(p):
            return i0 * p ** (1.0 / s) * s + diffuse_fn(i0, s, p) - ig

        p = _bisect_transmittance(residual, len(ig))
        return i0 * p ** (1.0 / s), None

    return model


def _kasten_airmass(s: np.ndarray) -> np.ndarray:
    """相対エアマス（Kasten 1966）。式 (8.42)。"""
    zenith_deg = 90.0 - np.degrees(np.arcsin(np.clip(s, -1.0, 1.0)))
    return 1.0 / (s + 0.15 * (93.885 - zenith_deg) ** -1.253)


def _bin(values: np.ndarray, edges: tuple[float, ...], *, closed_last: bool) -> np.ndarray:
    """edges[k] <= v < edges[k+1] を k（0 始まり）に割り当てる。範囲外は -1。"""
    out = np.full(values.shape, -1, dtype=np.int64)
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        last = k == len(edges) - 2
        inside = (values >= lo) & ((values <= hi) if (last and closed_last) else (values < hi))
        out[inside] = k
    return out


def _perez(ig, i0, s, kt, *, kt_prime_all, day, dew_point_c, use_delta_kt_prime, **_):
    """Perez et al. (1992) の DIRINT。式 (8.30)〜(8.42)。補正係数表は pvlib と同じ。"""
    kt = np.clip(kt, 0.0, 1.0)
    m = np.minimum(_kasten_airmass(s), _PEREZ_MAX_AIRMASS)
    cloudy = kt <= 0.6
    a = np.where(cloudy, 0.512 + kt * (-1.560 + kt * (2.286 - 2.222 * kt)),
                 -5.743 + kt * (21.77 + kt * (-27.49 + 11.56 * kt)))
    b = np.where(cloudy, 0.370 + 0.962 * kt, 41.40 + kt * (-118.5 + kt * (66.05 + 31.90 * kt)))
    c = np.where(cloudy, -0.280 + kt * (0.932 - 2.048 * kt),
                 -47.01 + kt * (184.2 + kt * (-222.0 + 73.81 * kt)))
    knc = 0.866 + m * (-0.122 + m * (0.0121 + m * (-0.000653 + 0.000014 * m)))
    disc = np.maximum(i0 * (knc - (a + b * np.exp(m * c))), 0.0)

    kt_prime = kt_prime_all[day]
    kt_bin = _bin(kt_prime, (0.0, 0.24, 0.4, 0.56, 0.7, 0.8, 1.0), closed_last=True)
    zenith_deg = 90.0 - np.degrees(np.arcsin(np.clip(s, -1.0, 1.0)))
    z_bin = _bin(zenith_deg, (0.0, 25.0, 40.0, 55.0, 70.0, 80.0, np.inf), closed_last=False)

    if use_delta_kt_prime:
        nxt = np.roll(kt_prime_all, -1)
        prv = np.roll(kt_prime_all, 1)
        if len(kt_prime_all) > 1:
            nxt[-1] = prv[-1]
            prv[0] = nxt[0]
        else:
            nxt[:] = kt_prime_all
            prv[:] = kt_prime_all
        delta = 0.5 * (np.abs(kt_prime_all - nxt) + np.abs(kt_prime_all - prv))
        d_bin = _bin(delta[day], (0.0, 0.015, 0.035, 0.07, 0.15, 0.3, 1.0), closed_last=True)
    else:
        d_bin = np.full(len(ig), 6, dtype=np.int64)

    if dew_point_c is not None:
        w = np.exp(0.07 * np.asarray(dew_point_c, dtype="float64")[day] - 0.075)  # 式 (8.41)
        w_bin = _bin(w, (0.0, 1.0, 2.0, 3.0, np.inf), closed_last=False)
        w_bin = np.where(np.isfinite(w), w_bin, 4)
    else:
        w_bin = np.full(len(ig), 4, dtype=np.int64)

    ok = (kt_bin >= 0) & (z_bin >= 0) & (d_bin >= 0) & (w_bin >= 0)
    x = np.zeros(len(ig))
    x[ok] = _DIRINT_TABLE[kt_bin[ok], z_bin[ok], d_bin[ok], w_bin[ok]]
    return disc * x, None


_MODELS = {
    "erbs": _erbs,
    "udagawa": _udagawa,
    "nagata": _bouguer_split(_nagata_diffuse),
    "watanabe": _bouguer_split(_watanabe_diffuse),
    "perez": _perez,
}


def split_global_irradiance(
    ghi: Any,
    altitude_deg: Any,
    day_of_year: Any,
    *,
    model: str = "erbs",
    dew_point_c: Any = None,
    solar_constant: float = SOLAR_CONSTANT_W,
    min_calc_altitude_deg: float = MIN_CALC_ALTITUDE_DEG,
    min_sun_alt_deg: float = 0.0,
    use_delta_kt_prime: bool = True,
) -> dict[str, np.ndarray]:
    """水平面全天日射量を法線面直達・水平面天空日射量に分ける（配列版）。

    Parameters
    ----------
    ghi : 水平面全天日射量 [W/m²]
    altitude_deg : 太陽高度 [deg]
    day_of_year : 年間通日（大気外日射量の距離補正に使う）
    model : "erbs"（既定）, "udagawa", "nagata", "watanabe", "perez"
    dew_point_c : 露点温度 [°C]。Perez だけが使う。None なら可降水量の区分を「なし」とする
    min_calc_altitude_deg : 計算に使う太陽高度の下限（既定 3°）
    min_sun_alt_deg : これ以下の太陽高度では全天日射量をすべて天空日射量とする（既定 0°）
    use_delta_kt_prime : Perez で前後の時刻との Kt' の差を使う（配列は時刻順であること）

    Returns
    -------
    dict: "kt"（晴天指数）, "dni"（法線面直達）, "dhi"（水平面天空）
    """
    key = str(model).strip().lower()
    if key not in _MODELS:
        raise ValueError(f"直散分離モデル {model!r} は未対応です。{SEPARATION_MODELS} から選んでください。")
    ig_all = np.atleast_1d(np.asarray(ghi, dtype="float64"))
    alt_all = np.atleast_1d(np.asarray(altitude_deg, dtype="float64"))
    i0_all = np.broadcast_to(extraterrestrial_normal(day_of_year, solar_constant), ig_all.shape).astype("float64")
    if alt_all.shape != ig_all.shape:
        raise ValueError("ghi と altitude_deg の長さが違います。")

    n = len(ig_all)
    kt_all = np.zeros(n)
    dni = np.zeros(n)
    dhi = np.where(np.isfinite(ig_all), np.maximum(ig_all, 0.0), np.nan)

    day = np.isfinite(ig_all) & np.isfinite(alt_all) & (alt_all > float(min_sun_alt_deg)) & (ig_all > 0.0)
    s_all = np.sin(np.radians(np.maximum(alt_all, float(min_calc_altitude_deg))))
    kt_all[day] = ig_all[day] / (i0_all[day] * s_all[day])

    if day.any():
        ig, i0, s, kt = ig_all[day], i0_all[day], s_all[day], kt_all[day]
        m_all = _kasten_airmass(s_all)
        factor = 1.031 * np.exp(-1.4 / (0.9 + 9.4 / m_all)) + 0.1  # 式 (8.39)
        kt_prime_all = np.where(day, np.clip(np.clip(kt_all, 0.0, 1.0) / factor, 0.0, 1.0), 0.0)
        ib, id_ = _MODELS[key](
            ig, i0, s, kt,
            kt_prime_all=kt_prime_all,
            day=day,
            dew_point_c=dew_point_c,
            use_delta_kt_prime=use_delta_kt_prime,
        )
        if ib is None:
            ib = (ig - id_) / s  # 式 (8.18)
        # 式 (8.16) を満たしたまま、Ib を 0 以上・大気外日射量以下、Id を 0 以上に収める。
        ib = np.clip(np.nan_to_num(ib, nan=0.0), 0.0, np.minimum(i0, ig / s))
        dni[day] = ib
        dhi[day] = ig - ib * s
    return {"kt": kt_all, "dni": dni, "dhi": dhi}


def sep_direct_diffuse(
    s_ig: pd.Series,
    s_hs: pd.Series,
    min_sun_alt_deg: float = 0.0,
    *,
    model: str = "erbs",
    dew_point: pd.Series | None = None,
    solar_constant: float = SOLAR_CONSTANT_W,
    min_calc_altitude_deg: float = MIN_CALC_ALTITUDE_DEG,
    use_delta_kt_prime: bool = True,
) -> pd.DataFrame:
    """全天日射量 [W/m²] と太陽高度 [deg] から直散分離を行い Kt/DHI/DNI を返す。

    年間通日は index（DatetimeIndex）から取る。DatetimeIndex でないときは距離補正をしない。
    """
    df = pd.DataFrame(index=s_ig.index)
    df[C.GHI] = s_ig.astype("float64")
    df[C.SOLAR_ALTITUDE_DEG] = s_hs.astype("float64")
    if isinstance(s_ig.index, pd.DatetimeIndex):
        doy = s_ig.index.dayofyear.to_numpy(dtype="float64")
    else:
        doy = np.full(len(s_ig), 365.0 / 4.0)  # cos(π/2) = 0 → 補正なし
    dew = None
    if dew_point is not None:
        dew = pd.Series(dew_point).reindex(s_ig.index).to_numpy(dtype="float64")
    out = split_global_irradiance(
        df[C.GHI].to_numpy(),
        df[C.SOLAR_ALTITUDE_DEG].to_numpy(),
        doy,
        model=model,
        dew_point_c=dew,
        solar_constant=solar_constant,
        min_calc_altitude_deg=min_calc_altitude_deg,
        min_sun_alt_deg=min_sun_alt_deg,
        use_delta_kt_prime=use_delta_kt_prime,
    )
    df[C.CLEARNESS_INDEX_KT] = out["kt"]
    df[C.DHI] = out["dhi"]
    df[C.DNI] = out["dni"]
    return df


__all__ = [
    "Kt",
    "Id",
    "Ib",
    "SEPARATION_MODELS",
    "SOLAR_CONSTANT_W",
    "MIN_CALC_ALTITUDE_DEG",
    "MAX_ATMOSPHERIC_TRANSMITTANCE",
    "extraterrestrial_normal",
    "split_global_irradiance",
    "sep_direct_diffuse",
]
