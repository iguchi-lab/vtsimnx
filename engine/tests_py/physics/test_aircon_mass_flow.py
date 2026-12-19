"""空調の処理熱量を移流と同じ質量流量で数える（#155）。

全館空調の住宅（教材18の保存入力）を冬・夏の48時間で解き、`aircon_sensible_heat` が
吸込ファン枝の ṁ c_p ΔT（ΔT は運転モードの向きの空調出口と吸込の温度差）と一致することを確かめる。既定（キーなし）と "mass" では vent_mass_flow_rate（ρ(T_吸込)·q）。
明示 "volume" では ρ0·q。
"""

from datetime import datetime
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

import app.solver_runner as sr
from app.builder import build_config

from .conftest import requires_solver

pytestmark = [pytest.mark.physics, requires_solver]

HOUSE = Path(__file__).resolve().parents[3] / "tutorials" / "house_annual_input.json.gz"
RHO0, CP = 1.2, 1006.0
AC, INLET, FAN = "全館空調", "2階ホール", "2階ホール->全館空調"
HOURS = 48
WINDOWS = {"heating": (24 * 9, 1), "cooling": (24 * 212, 2)}  # 1/10〜、8/1〜（入力の運転モード 1=暖房, 2=冷房）


def house(offset, balance):
    """教材18の make_house（rh95・温度優先）を offset 時から HOURS 時間切り出す。"""
    config = json.loads(gzip.decompress(HOUSE.read_bytes()))
    index = config["simulation"]["index"]
    n = len(index)

    def window(value):
        if isinstance(value, dict):
            return {key: window(item) for key, item in value.items()}
        if isinstance(value, list):
            return value[offset:offset + HOURS] if len(value) == n else [window(item) for item in value]
        return value

    config = window(config)
    config["simulation"]["index"] = {
        "start": datetime.fromisoformat(index[offset]).isoformat(),
        "end": datetime.fromisoformat(index[offset + HOURS - 1]).isoformat(),
        "length": HOURS, "timestep": 3600}
    if balance is not None:
        config["simulation"]["ventilation_balance"] = balance
    for ac in config["aircon"]:
        ac.pop("pre_rh", None)
        ac["control_mode"] = "temperature_priority"
        ac["ac_spec"].update(latent_method="rh95", bf=0.2, Af=0.133, Ao=4.84)
    return config


def column(art, out, name, key):
    schema = json.loads((art / "schema.json").read_text(encoding="utf-8"))
    keys = schema["series"][name]["keys"]
    data = np.fromfile(art / out["result_files"][name], dtype="<f4").astype(float)
    return data.reshape(-1, len(keys))[:, keys.index(key)]


@pytest.mark.parametrize("moist", [False, True], ids=["default", "moist"])
@pytest.mark.parametrize("season", WINDOWS)
@pytest.mark.parametrize("balance", [None, "mass", "volume"], ids=["mass_default", "mass", "volume"])
def test_aircon_sensible_heat_matches_advected_heat(solver_workdir, season, balance, moist):
    offset, mode = WINDOWS[season]
    raw = house(offset, balance)
    assert set(raw["aircon"][0]["mode"]) == {mode}
    cfg = build_config(raw, output_path=None)
    if moist:
        cfg["simulation"].setdefault("coupling", {})["moist_enthalpy_enabled"] = True
    cfg["simulation"]["log"] = {"verbosity": 0}
    out = sr.run_solver(cfg, run_id=f"ac_mass_{season}_{balance}", write_manifest=False)
    assert out["status"] == "ok", out.get("error")
    art = sr.resolve_artifact_path(str(out["artifact_dir"]))

    q = column(art, out, "vent_flow_rate", FAN)
    use_mass_balance = balance != "volume"
    m = column(art, out, "vent_mass_flow_rate", FAN) if use_mass_balance else RHO0 * q
    # aircon_sensible_heat はモードの向きの温度差だけを数える（逆向きは 0）。
    dt = column(art, out, "thermal_temperature", AC) - column(art, out, "thermal_temperature", INLET)
    dt = dt if season == "heating" else -dt
    sensible = column(art, out, "aircon_sensible_heat", AC)
    on = (column(art, out, "aircon_power", AC) > 0) & (dt > 0.5)
    assert on.sum() >= HOURS // 2

    # 出力は float32。ΔT の丸め（温度 ~1e-6 K）を見込んでも 1e-4 で十分に厳しい。
    xi = column(art, out, "humidity_x", INLET)
    xs = column(art, out, "humidity_x", AC)
    cp = CP + 1846 * (xi + xs) / 2
    np.testing.assert_allclose(sensible[on], (m * cp * dt)[on], rtol=1e-4)

    def enthalpy(key, x):
        t = column(art, out, "thermal_temperature", key)
        return CP * t + (2500800 + 1846 * t) * x

    total = sensible + column(art, out, "aircon_latent_heat", AC)
    expected = m * np.abs(enthalpy(AC, xs) - enthalpy(INLET, xi))
    np.testing.assert_allclose(total[on], expected[on], atol=0.02, rtol=0)
    ratio = m[on] / (RHO0 * q[on])
    if use_mass_balance:
        # 吸込の空気は暖房で ρ0 より重く、冷房で軽い。差が試験の分解能より十分大きいことも確かめる。
        # 1/10〜の吸込は 1.0047〜1.012、8/1〜は 0.975〜0.987（許容 1e-4 の40倍以上）。
        assert np.all(ratio > 1.004) if season == "heating" else np.all(ratio < 0.988)
    else:
        assert "vent_mass_flow_rate" not in out["result_files"]
