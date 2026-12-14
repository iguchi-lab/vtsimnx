"""simulation.ventilation_balance="mass"（#155 第3段）の出力と湿気の質量保存。"""

import json
from pathlib import Path

import pytest

import app.solver_runner as sr
from app.builder import build_config, build_config_with_warnings

from .conftest import requires_solver
from .helpers import read_series, run_from_raw

pytestmark = [pytest.mark.physics, requires_solver]

P_STD, R_DRY, RHO0 = 101325.0, 287.055, 1.2
T_OUT, T_ROOM, X_OUT = 0.0, 20.0, 0.003
SUPPLY = 0.02


def density(t):
    return P_STD / (R_DRY * (t + 273.15))


def raw(balance=None):
    def window(key, s, t, h):
        return {"key": key, "type": "simple_opening", "alpha": 0.65, "area": 0.01,
                "h_from": h, "h_to": h, "source": s, "target": t}

    simulation = {
        "index": {"start": "2025-01-01T00:00:00", "end": "2025-01-01T03:00:00", "length": 4, "timestep": 3600},
        "tolerance": {"ventilation": 1e-10, "thermal": 1e-6, "convergence": 1e-6},
    }
    if balance is not None:
        simulation["ventilation_balance"] = balance
    return {
        "simulation": simulation,
        "nodes": [
            {"key": "外部", "t": T_OUT, "x": X_OUT},
            {"key": "室", "t": T_ROOM, "x": X_OUT, "v": 50, "calc_p": True, "calc_x": True},
        ],
        "ventilation_branches": [
            window("外部->室||下窓", "外部", "室", 0.5),
            window("室->外部||上窓", "室", "外部", 5.5),
            {"key": "外部->室||給気", "vol": SUPPLY},
            {"key": "室->外部||排気", "vol": SUPPLY},
        ],
        "thermal_branches": [],
    }


# builder は同じノード対の枝を (01), (02) に番号付けする（入力順）。
LOW, HIGH, SUP, EXH = "外部->室(01)", "室->外部(01)", "外部->室(02)", "室->外部(02)"


def solve(cfg, workdir, run_id):
    return run_from_raw(raw_config=cfg, run_id=run_id, tmp_base_dir=workdir,
                        add_surface=False, add_capacity=False, add_moisture_capacity=False)


def test_default_mass_has_mass_flow_series(solver_workdir):
    out, _ = solve(raw(), solver_workdir, "vent_mass_default")
    assert "vent_mass_flow_rate" in out["result_files"]


def test_explicit_volume_has_no_mass_flow_series(solver_workdir):
    out, _ = solve(raw("volume"), solver_workdir, "vent_volume")
    assert "vent_mass_flow_rate" not in out["result_files"]


def test_mass_flow_series_and_humidity_conservation(solver_workdir):
    out, art = solve(raw("mass"), solver_workdir, "vent_mass")
    assert "vent_mass_flow_rate" in out["result_files"]
    q = {k: read_series(art, out, "vent_flow_rate", k) for k in (LOW, HIGH, SUP, EXH)}
    m = {k: read_series(art, out, "vent_mass_flow_rate", k) for k in q}
    # 窓は風上 ρ(T)·Q、指定風量は ρ0·vol。
    assert m[SUP] == pytest.approx([RHO0 * SUPPLY] * 4, rel=1e-6)
    assert m[EXH] == pytest.approx([RHO0 * SUPPLY] * 4, rel=1e-6)
    for t in range(4):
        assert q[LOW][t] > 0 and q[HIGH][t] > 0  # 冬の煙突効果: 下から入り上から出る
        assert m[LOW][t] == pytest.approx(density(T_OUT) * q[LOW][t], rel=1e-6)
        assert m[HIGH][t] == pytest.approx(density(T_ROOM) * q[HIGH][t], rel=1e-6)
        # 質量は閉じ、体積は熱膨張の分だけ閉じない
        assert m[LOW][t] == pytest.approx(m[HIGH][t], rel=1e-6)
        assert q[HIGH][t] / q[LOW][t] == pytest.approx(density(T_OUT) / density(T_ROOM), rel=1e-6)
    # 発湿がないので、室の絶対湿度は外気のまま（見かけの加湿がない）
    assert read_series(art, out, "humidity_x", "室") == pytest.approx([X_OUT] * 4, rel=1e-6)


# multinode_236_year（ε_v=1e-12）を "mass" で解くと、0始まり7394時だけ不合格になる（#155 第4段の記録）。
# LDK と 1・2Fホールの差圧が約 6.5e-9 Pa になり、同温の隙間36本の勾配が大きいため、
# 残りの補正（約 2e-14 Pa）が Ceres の停止条件より小さくなって r̃≈2.1e-12 で止まる。
# 直前の時刻の解から始めたときだけ起きるので、7393〜7394時の2時刻を切り出す。
YEAR_INPUT = Path(__file__).resolve().parents[2] / "app" / "test_json" / "multinode_236_year.json"
NEAR_ZERO_DP_OFFSET = 7393
RECORDED_VENT_TOLERANCE = 1e-12


def solve_near_zero_dp(balance, run_id, **tolerance):
    cfg = json.loads(YEAR_INPUT.read_text(encoding="utf-8"))
    for node in cfg["nodes"]:
        for key, value in node.items():
            if isinstance(value, list):
                node[key] = value[NEAR_ZERO_DP_OFFSET:NEAR_ZERO_DP_OFFSET + 2]
    cfg["simulation"]["index"] = {"start": "2025-11-05 02:00:00", "end": "2025-11-05 03:00:00",
                                  "length": 2, "timestep": 3600}
    cfg["simulation"]["ventilation_balance"] = balance
    built = build_config(cfg, output_path=None)
    # ventilation_relative と pressure_flow_linear_limit は計算用 JSON のキーで、builder は保持しない（第三章）。
    # サンプルは既定 mass で通るよう 1e-11 にしたので、記録時の 1e-12 をここで指定する。
    built["simulation"]["tolerance"]["ventilation"] = RECORDED_VENT_TOLERANCE
    built["simulation"]["tolerance"].update(tolerance)
    built["simulation"]["log"] = {"verbosity": 0}
    return sr.run_solver(built, run_id=run_id, write_manifest=False)


@pytest.mark.parametrize("balance, tolerance", [
    ("volume", {}),
    ("mass", {"ventilation": 1e-11}),
    ("mass", {"ventilation_relative": 1e-10}),
    ("mass", {"pressure_flow_linear_limit": 1e-8}),
], ids=["volume", "mass_tol1e-11", "mass_rtol1e-10", "mass_linear1e-8"])
def test_near_zero_dp_operating_settings(solver_workdir, balance, tolerance):
    out = solve_near_zero_dp(balance, f"near_zero_dp_{balance}", **tolerance)
    assert out["status"] == "ok", out.get("error")


def test_near_zero_dp_mass_tol1e_12_is_known_limit(solver_workdir):
    """既知の制約。合格するようになったら第七章 §2.2 と第4段の記録を更新する。"""
    out = solve_near_zero_dp("mass", "near_zero_dp_mass_1e-12")
    assert out["status"] == "error"
    assert out["error_code"] == "pressure_not_converged"
    rejection = [e for e in out["pressure_diagnostics"]["events"] if e["kind"] == "final_rejection"][-1]
    assert rejection["timestep"] == 2
    assert 1e-12 < abs(rejection["worst_residual"]["signed_m3_s"]) < 1e-11


def test_sample_year_input_solves_with_default_mass(solver_workdir):
    """同梱サンプルは ventilation_balance 省略（mass）のまま、7394時を含めて解ける（ε_v=1e-11）。"""
    cfg = json.loads(YEAR_INPUT.read_text(encoding="utf-8"))
    assert "ventilation_balance" not in cfg["simulation"]
    assert cfg["simulation"]["tolerance"]["ventilation"] == 1e-11
    for node in cfg["nodes"]:
        for key, value in node.items():
            if isinstance(value, list):
                node[key] = value[NEAR_ZERO_DP_OFFSET:NEAR_ZERO_DP_OFFSET + 2]
    cfg["simulation"]["index"] = {"start": "2025-11-05 02:00:00", "end": "2025-11-05 03:00:00",
                                  "length": 2, "timestep": 3600}
    built, warnings = build_config_with_warnings(cfg, output_path=None)
    assert not [w for w in warnings if "tolerance.ventilation" in w]
    built["simulation"]["log"] = {"verbosity": 0}
    out = sr.run_solver(built, run_id="sample_year_default_mass", write_manifest=False)
    assert out["status"] == "ok", out.get("error")


def test_builder_warns_small_ventilation_tolerance_with_mass():
    cfg = json.loads(YEAR_INPUT.read_text(encoding="utf-8"))
    cfg["simulation"]["tolerance"]["ventilation"] = 1e-12
    _, warnings = build_config_with_warnings(cfg, output_path=None)
    assert [w for w in warnings if "tolerance.ventilation=1e-12" in w]
    cfg["simulation"]["ventilation_balance"] = "volume"
    _, warnings = build_config_with_warnings(cfg, output_path=None)
    assert not [w for w in warnings if "tolerance.ventilation" in w]
