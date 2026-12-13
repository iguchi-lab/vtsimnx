"""任意面の日射熱取得量。列名は英語キー（``columns``）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import columns as C
from .solar_position import sun_loc, astro_sun_loc
from .solar_separation import SEPARATION_MODELS, sep_direct_diffuse
from .solar_shade import _normalize_shade_polygons, _shade_ratio_on_window, _to_window_local_2d


def eta(c):
    """角度補正の近似多項式
    P(c) = 2.3920·c − 3.8636·c^3 + 3.7568·c^5 − 1.3968·c^7
    Horner 形で評価して数値安定性と可読性を両立。
    """
    c2 = c * c
    return c * (2.3920 + c2 * (-3.8636 + c2 * (3.7568 + c2 * (-1.3968))))


def _select_target_surface(out: pd.DataFrame, *, glass: bool, normalize_glass: bool = False) -> pd.DataFrame:
    """壁面/ガラス面の内訳列を統一キーへそろえる。"""
    result = pd.DataFrame(index=out.index)
    result[C.COS_INCIDENCE] = out[C.COS_INCIDENCE]
    if glass:
        result[C.BEAM_ON_SURFACE] = out[C.BEAM_ON_GLASS]
        result[C.DIFFUSE_SKY_ON_SURFACE] = out[C.DIFFUSE_SKY_ON_GLASS]
        result[C.DIFFUSE_GROUND_REFLECTED] = out[C.DIFFUSE_GROUND_REFLECTED_GLASS]
        result[C.SOLAR_GAIN] = out[C.SOLAR_GAIN_GLASS]
    else:
        result[C.BEAM_ON_SURFACE] = out[C.BEAM_ON_SURFACE]
        result[C.DIFFUSE_SKY_ON_SURFACE] = out[C.DIFFUSE_SKY_ON_SURFACE]
        result[C.DIFFUSE_GROUND_REFLECTED] = out[C.DIFFUSE_GROUND_REFLECTED]
        result[C.SOLAR_GAIN] = out[C.SOLAR_GAIN_WALL]
    if normalize_glass:
        if not glass:
            raise ValueError("normalize_glass requires glass=True")
        flux_columns = [C.BEAM_ON_SURFACE, C.DIFFUSE_SKY_ON_SURFACE, C.DIFFUSE_GROUND_REFLECTED, C.SOLAR_GAIN]
        result[flux_columns] = result[flux_columns] / eta(1.0)
    return result


def _append_base_columns(result: pd.DataFrame, df_min: pd.DataFrame) -> pd.DataFrame:
    """デバッグ用の基礎列（Ib/Id/hs/AZs）を追記する。"""
    result[C.DNI] = df_min[C.DNI]
    result[C.DHI] = df_min[C.DHI]
    result[C.SOLAR_ALTITUDE_DEG] = df_min[C.SOLAR_ALTITUDE_DEG]
    result[C.SOLAR_AZIMUTH_DEG] = df_min[C.SOLAR_AZIMUTH_DEG]
    return result


def _convert_shade_coords_to_window_center(
    shade_coords,
    *,
    window_height: float,
    origin_mode: str,
) -> list[list[tuple[float, float, float]]]:
    """シェード座標を窓中心基準へ正規化する。"""
    shade_polys = _normalize_shade_polygons(shade_coords)
    shade_polys_center: list[list[tuple[float, float, float]]] = []
    for poly in shade_polys:
        poly_center: list[tuple[float, float, float]] = []
        for x, y, z in poly:
            xx, yy = _to_window_local_2d(x, y, window_height=window_height, origin_mode=origin_mode)
            poly_center.append((xx, yy, float(z)))
        shade_polys_center.append(poly_center)
    return shade_polys_center


def _apply_shade_to_direct_components(out: pd.DataFrame, sunlit: pd.Series) -> pd.DataFrame:
    """直達成分へ日向率を掛けて、合計列を再計算する。"""
    out[C.BEAM_ON_SURFACE] = out[C.BEAM_ON_SURFACE] * sunlit
    out[C.BEAM_ON_GLASS] = out[C.BEAM_ON_GLASS] * sunlit
    out[C.SOLAR_GAIN_WALL] = (
        out[C.BEAM_ON_SURFACE] + out[C.DIFFUSE_SKY_ON_SURFACE] + out[C.DIFFUSE_GROUND_REFLECTED]
    )
    out[C.SOLAR_GAIN_GLASS] = (
        out[C.BEAM_ON_GLASS]
        + out[C.DIFFUSE_SKY_ON_GLASS]
        + out[C.DIFFUSE_GROUND_REFLECTED_GLASS]
    )
    return out


def _solar_gain_by_angles_from_solar_df(
    df_solar: pd.DataFrame,
    *,
    azimuth_deg: float,
    tilt_deg: float,
    solar_mode: str = "all",
    albedo: float = 0.1,
    glass_tau_diffuse: float = 0.808,
) -> pd.DataFrame:
    """
    必要な中間列（Ib/Id と太陽位置）を持つ DataFrame から、任意の面（方位角/傾斜角）の
    日射熱取得量（壁面/ガラス面）を計算する（内部ユーティリティ）。

    入力:
      df_solar: 内部計算用DataFrame（少なくとも以下の列が必要）
        - dni
        - dhi
        - sin_solar_altitude
        - cos_solar_altitude
        - solar_azimuth_deg （0=南, -90=東, +90=西, ±180=北）

    角度の定義:
      - 方位角: 面の法線方位 [deg]（本コードのAZs座標系）
      - 傾斜角: 面の傾斜角 [deg]（0=水平上向き, 90=鉛直）

    出力:
      壁面: 直達 + 拡散 + 反射
      ガラス面: 直達(eta補正) + 拡散/反射(一定透過率)

    注:
      既存の E/S/W/N の結果との整合のため、拡散/反射は「垂直面(=0.5)」を基準に
      傾斜角に応じて view factor でスケールする簡易モデルを採用する。
    """
    if solar_mode not in ("all", "diffuse_only"):
        raise ValueError(f"solar_mode must be 'all' or 'diffuse_only', got {solar_mode!r}")
    required = [
        C.DNI,
        C.DHI,
        C.SIN_SOLAR_ALTITUDE,
        C.COS_SOLAR_ALTITUDE,
        C.SOLAR_AZIMUTH_DEG,
    ]
    missing = [c for c in required if c not in df_solar.columns]
    if missing:
        raise KeyError(f"solar_gain_by_angles: df_solar に必要列がありません: {missing}")

    ib = df_solar[C.DNI].astype("float64")
    id_ = df_solar[C.DHI].astype("float64")
    sin_hs = df_solar[C.SIN_SOLAR_ALTITUDE].astype("float64")
    cos_hs = df_solar[C.COS_SOLAR_ALTITUDE].astype("float64")
    azs = df_solar[C.SOLAR_AZIMUTH_DEG].astype("float64")

    beta = np.radians(float(tilt_deg))
    gamma = float(azimuth_deg)

    # 入射角の余弦 cos(theta)
    # cosθ = sin(hs)*cosβ + cos(hs)*sinβ*cos(AZs-γ)
    cos_theta = (
        sin_hs * float(np.cos(beta))
        + cos_hs * float(np.sin(beta)) * np.cos(np.radians(azs - gamma))
    )
    cos_theta = np.maximum(cos_theta, 0.0)

    # 直達（面上）
    ib_surf = ib * cos_theta
    if solar_mode == "diffuse_only":
        ib_surf = ib_surf * 0.0

    # 拡散/反射（等方モデル + 地面反射の簡易モデル）
    # - Id は水平面拡散（DHI）
    # - Ib は法線面直達（DNI）
    # - 水平面全天（GHI）= DHI + DNI*sin(hs)
    # 傾斜角で view factor:
    #   F_sky   = (1+cosβ)/2, F_ground = (1-cosβ)/2
    f_sky = (1.0 + float(np.cos(beta))) / 2.0
    f_gnd = (1.0 - float(np.cos(beta))) / 2.0
    id_d = id_ * f_sky
    ib_for_ref = ib if solar_mode == "all" else (ib * 0.0)
    ghi = id_ + ib_for_ref * np.maximum(sin_hs, 0.0)
    id_r = ghi * float(albedo) * f_gnd

    wall_gain = ib_surf + id_d + id_r

    # ガラス（直達はeta(cosθ)で角度補正、拡散/反射は一定透過率）
    ib_glass = ib_surf * eta(cos_theta)
    if solar_mode == "diffuse_only":
        ib_glass = ib_glass * 0.0
    id_d_g = id_d * float(glass_tau_diffuse)
    id_r_g = id_r * float(glass_tau_diffuse)
    glass_gain = ib_glass + id_d_g + id_r_g

    out = pd.DataFrame(index=df_solar.index)
    out[C.COS_INCIDENCE] = cos_theta
    out[C.BEAM_ON_SURFACE] = ib_surf
    out[C.DIFFUSE_SKY_ON_SURFACE] = id_d
    out[C.DIFFUSE_GROUND_REFLECTED] = id_r
    out[C.SOLAR_GAIN_WALL] = wall_gain

    out[C.BEAM_ON_GLASS] = ib_glass
    out[C.DIFFUSE_SKY_ON_GLASS] = id_d_g
    out[C.DIFFUSE_GROUND_REFLECTED_GLASS] = id_r_g
    out[C.SOLAR_GAIN_GLASS] = glass_gain

    return out


def _solar_base(
    *,
    ghi: pd.Series | None,
    dni: pd.Series | None,
    dhi: pd.Series | None,
    lat_deg: float,
    lon_deg: float,
    use_astro: bool,
    time_alignment: str,
    timestamp_ref: str,
    min_sun_alt_deg: float,
    separation_model: str = "erbs",
    dew_point: pd.Series | None = None,
) -> pd.DataFrame:
    """
    太陽位置（sin/cos/角度）と、Ib/Id（法線面直達・水平面拡散）だけを作る最小ユーティリティ。
    """
    if str(separation_model).strip().lower() not in SEPARATION_MODELS:
        raise ValueError(
            f"separation_model は {SEPARATION_MODELS} のいずれかです。got {separation_model!r}"
        )
    _validate_solar_base_args(
        time_alignment=time_alignment,
        timestamp_ref=timestamp_ref,
        min_sun_alt_deg=min_sun_alt_deg,
    )
    _validate_solar_input_combo(ghi=ghi, dni=dni, dhi=dhi)
    idx = _validate_and_resolve_base_index(ghi=ghi, dni=dni, dhi=dhi)
    td = _auto_td_from_index(idx, time_alignment=time_alignment, timestamp_ref=timestamp_ref)
    df_sun = _build_sun_df(idx, lat_deg=lat_deg, lon_deg=lon_deg, use_astro=use_astro, td=td)

    if dni is not None and dhi is not None:
        df_min = _build_df_min_from_dni_dhi(idx=idx, dni=dni, dhi=dhi)
        return pd.concat([df_min, df_sun], axis=1)

    if ghi is None:
        raise TypeError("solar_gain_by_angles: ghi がありません。")

    ig = ghi.astype("float64")
    if dni is not None:
        df_min = _build_df_min_from_ghi_dni(
            idx=idx,
            ig=ig,
            dni=dni,
            df_sun=df_sun,
            min_sun_alt_deg=float(min_sun_alt_deg),
        )
        return pd.concat([df_min, df_sun], axis=1)

    df_min = _build_df_min_from_ghi_only(
        ig=ig,
        df_sun=df_sun,
        min_sun_alt_deg=float(min_sun_alt_deg),
        separation_model=separation_model,
        dew_point=dew_point,
    )
    return pd.concat([df_min, df_sun], axis=1)


def _validate_solar_base_args(*, time_alignment: str, timestamp_ref: str, min_sun_alt_deg: float) -> None:
    if time_alignment not in ("center", "timestamp"):
        raise ValueError(f"time_alignment must be 'center' or 'timestamp', got {time_alignment!r}")
    if timestamp_ref not in ("start", "end"):
        raise ValueError(f"timestamp_ref must be 'start' or 'end', got {timestamp_ref!r}")
    if not (0.0 <= float(min_sun_alt_deg) <= 90.0):
        raise ValueError(f"min_sun_alt_deg must be in [0, 90], got {min_sun_alt_deg!r}")


def _validate_solar_input_combo(*, ghi: pd.Series | None, dni: pd.Series | None, dhi: pd.Series | None) -> None:
    if ghi is None and not (dni is not None and dhi is not None):
        raise TypeError("solar_gain_by_angles: ghi または (dni and dhi) を指定してください。")
    if ghi is not None and dni is None and dhi is not None:
        raise TypeError(
            "solar_gain_by_angles: ghi + dhi の組み合わせは未対応です。ghi のみ、ghi + dni、または dni + dhi を指定してください。"
        )


def _validate_series_index(name: str, s: pd.Series | None) -> None:
    if s is not None and not isinstance(s.index, pd.DatetimeIndex):
        raise TypeError(f"solar_gain_by_angles: {name} index must be DatetimeIndex.")


def _validate_and_resolve_base_index(
    *, ghi: pd.Series | None, dni: pd.Series | None, dhi: pd.Series | None
) -> pd.DatetimeIndex:
    _validate_series_index("ghi", ghi)
    _validate_series_index("dni", dni)
    _validate_series_index("dhi", dhi)

    if ghi is not None:
        base_idx = ghi.index
    elif dni is not None:
        base_idx = dni.index
    else:
        raise TypeError("solar_gain_by_angles: 入力インデックスを決定できません。")

    if dni is not None and not dni.index.equals(base_idx):
        raise ValueError("solar_gain_by_angles: dni index must match ghi index.")
    if dhi is not None and not dhi.index.equals(base_idx):
        if ghi is not None:
            raise ValueError("solar_gain_by_angles: dhi index must match ghi index.")
        raise ValueError("solar_gain_by_angles: dhi index must match dni index.")
    return base_idx


def _auto_td_from_index(idx: pd.DatetimeIndex, *, time_alignment: str, timestamp_ref: str) -> float:
    if time_alignment == "timestamp":
        return 0.0
    if len(idx) < 2:
        return 0.0
    delta_h = (idx[1] - idx[0]).total_seconds() / 3600.0
    sgn = 1.0 if timestamp_ref == "start" else -1.0
    return sgn * delta_h / 2.0


def _build_sun_df(
    idx: pd.DatetimeIndex, *, lat_deg: float, lon_deg: float, use_astro: bool, td: float
) -> pd.DataFrame:
    if not use_astro:
        return sun_loc(idx, lat=lat_deg, lon=lon_deg, td=td)

    return astro_sun_loc(idx, lat=lat_deg, lon=lon_deg, td=td)


def _build_df_min_from_dni_dhi(*, idx: pd.DatetimeIndex, dni: pd.Series, dhi: pd.Series) -> pd.DataFrame:
    df_min = pd.DataFrame(index=idx)
    df_min[C.DNI] = dni.astype("float64")
    df_min[C.DHI] = dhi.astype("float64")
    return df_min


def _build_df_min_from_ghi_dni(
    *,
    idx: pd.DatetimeIndex,
    ig: pd.Series,
    dni: pd.Series,
    df_sun: pd.DataFrame,
    min_sun_alt_deg: float,
) -> pd.DataFrame:
    sin_hs = df_sun[C.SIN_SOLAR_ALTITUDE].astype("float64")
    hs = df_sun[C.SOLAR_ALTITUDE_DEG].astype("float64")
    day = (hs > float(min_sun_alt_deg)) & (sin_hs > 0)

    ib_in = dni.astype("float64")
    ib_used = pd.Series(0.0, index=idx)
    id_used = pd.Series(0.0, index=idx)
    if day.any():
        ib_h = ib_in[day] * sin_hs[day]
        ib_cap = ig[day] / sin_hs[day]
        ib_eff = np.where(ib_h > ig[day], ib_cap, ib_in[day])
        ib_used.loc[day] = ib_eff
        id_eff = ig[day] - ib_used.loc[day] * sin_hs[day]
        id_used.loc[day] = np.maximum(id_eff, 0.0)

    df_min = pd.DataFrame(index=idx)
    df_min[C.DNI] = ib_used
    df_min[C.DHI] = id_used
    df_min[C.GHI] = ig
    return df_min


def _build_df_min_from_ghi_only(
    *,
    ig: pd.Series,
    df_sun: pd.DataFrame,
    min_sun_alt_deg: float,
    separation_model: str = "erbs",
    dew_point: pd.Series | None = None,
) -> pd.DataFrame:
    df_sep = sep_direct_diffuse(
        ig,
        df_sun[C.SOLAR_ALTITUDE_DEG],
        min_sun_alt_deg=min_sun_alt_deg,
        model=separation_model,
        dew_point=dew_point,
    )
    df_min = pd.DataFrame(index=ig.index)
    df_min[C.DNI] = df_sep[C.DNI]
    df_min[C.DHI] = df_sep[C.DHI]
    df_min[C.GHI] = ig
    return df_min


def solar_gain_by_angles(
    *,
    azimuth_deg: float,
    tilt_deg: float,
    lat_deg: float = 36.00,
    lon_deg: float = 140.00,
    ghi: pd.Series | None = None,
    dni: pd.Series | None = None,
    dhi: pd.Series | None = None,
    glass: bool = False,
    normalize_glass: bool = False,
    return_details: bool = False,
    use_astro: bool = False,
    time_alignment: str = "timestamp",
    timestamp_ref: str = "start",
    min_sun_alt_deg: float = 0.0,
    solar_mode: str = "all",
    albedo: float = 0.1,
    glass_tau_diffuse: float = 0.808,
    separation_model: str = "erbs",
    dew_point: pd.Series | None = None,
) -> pd.DataFrame | pd.Series:
    """
    任意の緯度/経度/方位角/傾斜角で、壁面またはガラス面の日射熱取得量を返す。
    引数名は英字に統一:
      - azimuth_deg(旧: 方位角), tilt_deg(旧: 傾斜角)
      - lat_deg(旧: 緯度), lon_deg(旧: 経度)
      - solar_mode(旧: 日射モード)

    入力（日射）の指定は以下のいずれか:
      - ghi のみ（直散分離。separation_model で Erbs（既定）/ Udagawa / Nagata / Watanabe / Perez）
      - ghi + dni（Id を復元）
      - dni + dhi（そのまま使用）

    glass:
      - False: 壁面の日射熱取得量を返す（既定）
      - True : ガラス面の日射熱取得量を返す

    return_details:
      - False: 日射熱取得量のみ（Series）を返す（既定）
      - True : 詳細列 + 基礎列（Ib/Id/hs/AZs）をDataFrameで返す

    solar_mode:
      - "all": 直達 + 拡散 + 反射
      - "diffuse_only": 日陰などを想定し、直達は 0 扱い（反射は拡散由来のみ）

    separation_model / dew_point:
      - ghi のみを与えたときの直散分離モデル（既定 "erbs"）。
      - dew_point（露点温度 [°C]、ghi と同じ index）は "perez" だけが使う。
    """
    df_min = _solar_base(
        ghi=ghi,
        dni=dni,
        dhi=dhi,
        lat_deg=float(lat_deg),
        lon_deg=float(lon_deg),
        use_astro=bool(use_astro),
        time_alignment=time_alignment,
        timestamp_ref=timestamp_ref,
        min_sun_alt_deg=float(min_sun_alt_deg),
        separation_model=separation_model,
        dew_point=dew_point,
    )
    out = _solar_gain_by_angles_from_solar_df(
        df_min,
        azimuth_deg=azimuth_deg,
        tilt_deg=tilt_deg,
        solar_mode=solar_mode,
        albedo=albedo,
        glass_tau_diffuse=glass_tau_diffuse,
    )
    result = _select_target_surface(out, glass=glass, normalize_glass=normalize_glass)

    if not return_details:
        return result[C.SOLAR_GAIN].rename(C.SOLAR_GAIN)

    return _append_base_columns(result, df_min)


def solar_gain_by_angles_with_shade(
    *,
    azimuth_deg: float,
    tilt_deg: float,
    window_width: float,
    window_height: float,
    shade_coords,
    shade_origin_mode: str = "window_center",
    lat_deg: float = 36.00,
    lon_deg: float = 140.00,
    ghi: pd.Series | None = None,
    dni: pd.Series | None = None,
    dhi: pd.Series | None = None,
    glass: bool = False,
    normalize_glass: bool = False,
    return_details: bool = False,
    use_astro: bool = False,
    time_alignment: str = "timestamp",
    timestamp_ref: str = "start",
    min_sun_alt_deg: float = 0.0,
    solar_mode: str = "all",
    albedo: float = 0.1,
    glass_tau_diffuse: float = 0.808,
    separation_model: str = "erbs",
    dew_point: pd.Series | None = None,
) -> pd.DataFrame | pd.Series:
    """
    solar_gain_by_angles に、窓とシェード形状を考慮した直達遮蔽を加えた版。
    引数名は英字に統一:
      - window_width/window_height(旧: 窓幅/窓高さ)
      - shade_coords/shade_origin_mode(旧: シェード座標/シェード座標基準)

    - 拡散/反射の計算は solar_gain_by_angles と同一。
    - 直達のみ、窓の被影率 η により (1-η) を掛ける。
    glass:
      - False: 壁面の日射熱取得量を返す（既定）
      - True : ガラス面の日射熱取得量を返す

    return_details:
      - False: 日射熱取得量のみ（Series）を返す（既定）
      - True : 詳細列 + 基礎列（Ib/Id/hs/AZs）をDataFrameで返す


    shade_coords:
      - 単一ポリゴン: list[(x, y, z), ...]（3点以上）
      - 複数ポリゴン: list[list[(x, y, z), ...], ...]
      - 窓ローカル座標 [m]:
          x: 右正, y: 上正, z: 外向き法線方向正（窓面は z=0）
      - shade_origin_mode:
          "window_center": 窓中心基準
          "window_top_center": 窓上端中央基準
    """
    if solar_mode not in ("all", "diffuse_only"):
        raise ValueError(f"solar_mode must be 'all' or 'diffuse_only', got {solar_mode!r}")

    w = float(window_width)
    h = float(window_height)
    if w <= 0.0 or h <= 0.0:
        raise ValueError(f"window_width/window_height must be > 0, got {(window_width, window_height)}")

    df_min = _solar_base(
        ghi=ghi,
        dni=dni,
        dhi=dhi,
        lat_deg=float(lat_deg),
        lon_deg=float(lon_deg),
        use_astro=bool(use_astro),
        time_alignment=time_alignment,
        timestamp_ref=timestamp_ref,
        min_sun_alt_deg=float(min_sun_alt_deg),
        separation_model=separation_model,
        dew_point=dew_point,
    )

    shade_polys_center = _convert_shade_coords_to_window_center(
        shade_coords,
        window_height=h,
        origin_mode=shade_origin_mode,
    )

    eta_shade = _shade_ratio_on_window(
        azs_deg=df_min[C.SOLAR_AZIMUTH_DEG].astype("float64"),
        hs_deg=df_min[C.SOLAR_ALTITUDE_DEG].astype("float64"),
        surface_az_deg=float(azimuth_deg),
        surface_tilt_deg=float(tilt_deg),
        window_width=w,
        window_height=h,
        shade_polygons_xyz=shade_polys_center,
    )
    sunlit = 1.0 - eta_shade

    out = _solar_gain_by_angles_from_solar_df(
        df_min,
        azimuth_deg=azimuth_deg,
        tilt_deg=tilt_deg,
        solar_mode=solar_mode,
        albedo=albedo,
        glass_tau_diffuse=glass_tau_diffuse,
    )
    out = _apply_shade_to_direct_components(out, sunlit)
    result = _select_target_surface(out, glass=glass, normalize_glass=normalize_glass)

    result[C.SHADE_RATIO] = eta_shade
    result[C.SUNLIT_RATIO] = sunlit

    if not return_details:
        return result[C.SOLAR_GAIN].rename(C.SOLAR_GAIN)

    return _append_base_columns(result, df_min)


__all__ = [
    "eta",
    "solar_gain_by_angles",
    "solar_gain_by_angles_with_shade",
]
