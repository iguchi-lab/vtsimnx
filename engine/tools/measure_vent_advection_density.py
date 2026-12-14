"""Advection density rho0*Q vs rho(T_upwind)*Q (Issue #155, stage 2).

Measurement only; the solver in the repository is not changed.

``ventilation`` part (annual, ventilation-only inputs): the unchanged solver is
run for every hour, its accepted pressures are reproduced in float64 with the
stage-1 flow laws (``measure_vent_mass_balance.Network``), and the mass balance
(M1) is solved from them. Per hour the advected sensible heat into calc_p nodes
and the node mass imbalance are evaluated for

* S0 (current): volume balance, rho0*Q,
* S1 (advection only): volume balance, rho(T_up)*Q,
* S2 (simultaneous): mass balance M1, rho(T_up)*Q.

``house`` part (annual standard house with feedback): the solver is rebuilt
with ``docs/records/validation/vent_advection_density_experiment.patch`` and
run with ``VTSIMNX_EXPERIMENT_ADVECTION_RHO`` unset / ``heat`` / ``all``.
"""
import argparse
import copy
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine"), str(ROOT / "engine" / "tools")]
from app import solver_runner as sr  # noqa: E402
from app.builder import build_config  # noqa: E402
from measure_vent_mass_balance import G, LINEAR_LIMIT, P_STD, R_DRY, RHO0, Network, density  # noqa: E402
from rac_criepi_standard_house import AC_MODE_COOLING, AC_MODE_HEATING, load_json  # noqa: E402
from tests_py.physics.helpers import read_series_matrix  # noqa: E402

CP_AIR = 1005.0
TEST_JSON = ROOT / "engine" / "app" / "test_json"
VENT_INPUTS = ["multinode_236_year.json", "onenode_239_year.json"]
# 記録の計測は同梱サンプルの ε_v=1e-12 で行った。サンプルは既定 mass で通るよう 1e-11 に
# 変えたので（#229 の追補）、記録を再現するときは 1e-12 に戻す。
RECORDED_YEAR_VENT_TOLERANCE = 1e-12
YEAR_SAMPLES = ("multinode_236_year", "onenode_239_year", "onenode_fan_236_year")

HOUSE_INPUTS = {
    "ac4": TEST_JSON / "vs_simheat_8760.json.gz",
    "free_running": TEST_JSON / "vs_simheat_8760_free_running.json.gz",
}
OUTDOOR = "外部"
ENV = "VTSIMNX_EXPERIMENT_ADVECTION_RHO"


class HourlyNetwork(Network):
    """Network whose boundary temperatures and pressures are set per hour."""

    def __init__(self, raw):
        hour0 = copy.deepcopy(raw)
        for node in hour0["nodes"]:
            for k in ("t", "p"):
                if isinstance(node.get(k), list):
                    node[k] = node[k][0]
        super().__init__(hour0)
        nodes = {n["key"]: n for n in raw["nodes"]}
        n_hours = int(raw["simulation"]["index"]["length"])

        def series(key, field, default):
            v = nodes[key].get(field, default)
            return np.asarray(v, dtype=float) if isinstance(v, list) else np.full(n_hours, float(v))

        self.t_series = np.stack([series(k, "t", 20.0) for k in self.keys], axis=1)
        self.p_series = np.stack([series(k, "p", 0.0) for k in self.keys], axis=1)
        self.pos = np.full(len(self.keys), -1)
        self.pos[self.unknown] = np.arange(len(self.unknown))

    def set_hour(self, h):
        self.temp = self.t_series[h]
        self.rho = density(self.temp)
        self.p_fixed = self.p_series[h].copy()

    def solve(self, start, mass=False, opening_rho_upwind=False, tol=1e-14, max_iter=100):
        m = len(self.unknown)
        ps, pt = self.pos[self.src], self.pos[self.dst]

        def residual(xv):
            q, dq, up = self.flows(self.pressures(xv), opening_rho_upwind)
            w = self.rho[up] if mass else None
            return self.balances(q, w)[self.unknown], q, dq, up

        x = np.array(start, dtype=float)
        r, q, dq, up = residual(x)
        for _ in range(max_iter):
            norm = np.max(np.abs(r))
            if norm <= tol:
                break
            g = (self.rho[up] if mass else 1.0) * dq
            jac = np.zeros(m * m)
            for row, sign in ((pt, 1.0), (ps, -1.0)):
                for col, csign in ((ps, 1.0), (pt, -1.0)):
                    ok = (row >= 0) & (col >= 0)
                    np.add.at(jac, row[ok] * m + col[ok], sign * csign * g[ok])
            jac = jac.reshape(m, m)
            try:
                step = np.linalg.solve(jac, -r)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(jac, -r, rcond=None)[0]
            lam = 1.0
            while lam > 1e-6:
                cand = residual(x + lam * step)
                if np.max(np.abs(cand[0])) < norm:
                    break
                lam *= 0.5
            x = x + lam * step
            r, q, dq, up = cand
        return x, float(np.max(np.abs(r)))


def run_solver(cfg, run_id, solver, env_value=None):
    sr.SOLVER_EXE = Path(solver).resolve()
    prev = os.environ.pop(ENV, None)
    if env_value is not None:
        os.environ[ENV] = env_value
    try:
        out = sr.run_solver(cfg, run_id=run_id, write_manifest=False)
    finally:
        os.environ.pop(ENV, None)
        if prev is not None:
            os.environ[ENV] = prev
    if out.get("status") != "ok":
        raise RuntimeError(f"{run_id}: {out.get('error')}")
    return out, sr.resolve_artifact_path(out["artifact_dir"])


def advection_terms(net, q, up):
    """Sensible heat [W] into calc_p nodes (downstream, difference form) and node mass imbalance."""
    down = np.where(up == net.src, net.dst, net.src)
    into_calc = net.calc[down]
    dT = net.temp[up] - net.temp[down]
    vol_heat = np.where(into_calc, np.abs(q) * dT, 0.0) * CP_AIR
    h0 = RHO0 * float(np.sum(vol_heat))
    h_up = float(np.sum(net.rho[up] * vol_heat))
    mass = net.balances(q, net.rho[up])[net.unknown]
    boundary = ~net.calc
    m = net.rho[up] * np.abs(q)
    inflow = boundary[up] & net.calc[down]
    outflow = net.calc[up] & boundary[down]
    q_in = float(np.sum(np.abs(q)[inflow]))
    q_out = float(np.sum(np.abs(q)[outflow]))
    m_in, m_out = float(np.sum(m[inflow])), float(np.sum(m[outflow]))
    return {"h_rho0": h0, "h_upwind": h_up, "q_in": q_in, "q_out": q_out, "m_in": m_in, "m_out": m_out,
            "max_abs_mass_imbalance": float(np.max(np.abs(mass)))}


def measure_ventilation_input(file_name, solver, work):
    raw = json.loads((TEST_JSON / file_name).read_text(encoding="utf-8"))
    if Path(file_name).stem in YEAR_SAMPLES:
        raw["simulation"]["tolerance"]["ventilation"] = RECORDED_YEAR_VENT_TOLERANCE
    cfg = build_config(raw, output_path=None, add_surface=False, add_capacity=False, add_moisture_capacity=False)
    cfg["simulation"].setdefault("log", {})["verbosity"] = 0
    out, art = run_solver(cfg, f"adv155_{Path(file_name).stem}", solver)
    p_keys, p_rows = read_series_matrix(art, out, "vent_pressure")
    q_keys, q_rows = read_series_matrix(art, out, "vent_flow_rate")
    net = HourlyNetwork(cfg)
    p_idx = [p_keys.index(net.keys[i]) for i in net.unknown]
    q_idx = [q_keys.index(k) for k in net.branch_keys]
    rows = []
    worst = {"pressure_pa": 0.0, "flow_m3s": 0.0, "volume_residual_m3s": 0.0, "mass_residual_kgs": 0.0}
    for h in range(len(p_rows)):
        net.set_hour(h)
        start = np.asarray(p_rows[h], dtype=float)[p_idx]
        x_v, res_v = net.solve(start)
        q_v, _, up_v = net.flows(net.pressures(x_v))
        x_m, res_m = net.solve(x_v, mass=True)
        q_m, _, up_m = net.flows(net.pressures(x_m))
        worst["pressure_pa"] = max(worst["pressure_pa"], float(np.max(np.abs(x_v - start))))
        worst["flow_m3s"] = max(worst["flow_m3s"], float(np.max(np.abs(q_v - np.asarray(q_rows[h])[q_idx]))))
        worst["volume_residual_m3s"] = max(worst["volume_residual_m3s"], res_v)
        worst["mass_residual_kgs"] = max(worst["mass_residual_kgs"], res_m)
        v, m = advection_terms(net, q_v, up_v), advection_terms(net, q_m, up_m)
        t_out = float(np.mean(net.temp[~net.calc]))
        t_in = float(np.mean(net.temp[net.calc]))
        rows.append((t_in - t_out, v["h_rho0"], v["h_upwind"], m["h_upwind"], v["q_in"], m["q_in"], m["q_out"],
                     v["m_in"], v["m_out"], v["max_abs_mass_imbalance"]))
    a = np.asarray(rows)
    dT, h0, h1, h2, qv_in, qm_in, qm_out, mv_in, mv_out, _ = a.T

    def season(mask):
        if not mask.any():
            return None
        s0, s1, s2 = (float(np.sum(x[mask])) / 1000.0 for x in (h0, h1, h2))  # Wh -> kWh (1 h steps)
        return {
            "hours": int(mask.sum()),
            "mean_delta_t_k": float(np.mean(dT[mask])),
            "advected_heat_kwh": {"S0_rho0": s0, "S1_upwind_volume_balance": s1, "S2_upwind_mass_balance": s2},
            "advected_heat_change": {"S1_vs_S0": s1 / s0 - 1.0 if s0 else 0.0,
                                     "S2_vs_S0": s2 / s0 - 1.0 if s0 else 0.0},
            "infiltration_m3": {"S0_S1": float(np.sum(qv_in[mask])) * 3600.0,
                                "S2": float(np.sum(qm_in[mask])) * 3600.0},
            "S1_building_mass_imbalance": float((np.sum(mv_in[mask]) - np.sum(mv_out[mask]))
                                                / (0.5 * np.sum(mv_in[mask] + mv_out[mask]))),
            "S2_volume_outflow_over_inflow": float(np.sum(qm_out[mask]) / np.sum(qm_in[mask])),
        }

    hourly_change = np.where(np.abs(h0) > 1.0, h2 / np.where(np.abs(h0) > 1.0, h0, 1.0) - 1.0, 0.0)
    rel_imb = (mv_in - mv_out) / np.where(mv_in + mv_out > 0, 0.5 * (mv_in + mv_out), 1.0)
    return {
        "input": file_name,
        "input_sha256": hashlib.sha256((TEST_JSON / file_name).read_bytes()).hexdigest(),
        "hours": len(rows),
        "calc_p_nodes": int(len(net.unknown)),
        "branches": int(len(net.branch_keys)),
        "reproduction_worst": worst,
        "outdoor_temperature_c": {"min": float(np.min(net.t_series[:, ~net.calc])),
                                  "max": float(np.max(net.t_series[:, ~net.calc]))},
        "annual": season(np.ones(len(rows), dtype=bool)),
        "heating_side_dT_gt_0": season(dT > 0.0),
        "cooling_side_dT_lt_0": season(dT < 0.0),
        "hourly_S2_vs_S0_heat_change": {"p5": float(np.percentile(hourly_change, 5)),
                                        "p50": float(np.percentile(hourly_change, 50)),
                                        "p95": float(np.percentile(hourly_change, 95))},
        "hourly_S1_building_mass_imbalance": {"min": float(np.min(rel_imb)), "max": float(np.max(rel_imb)),
                                              "p95_abs": float(np.percentile(np.abs(rel_imb), 95))},
    }


def humid_variant(raw, rh_pct=60.0):
    """Enable humidity: outdoor x from rh_pct, calc_x on ventilated rooms (no moisture sources)."""
    from vtsimnx.archenv.archenv import humidity_ratio_from_rh
    raw = copy.deepcopy(raw)
    rooms = set()
    for b in raw["ventilation_branches"]:
        rooms.update(k.strip() for k in b["key"].split("->"))
    outdoor = next(n for n in raw["nodes"] if n["key"] == OUTDOOR)
    outdoor["x"] = [float(x) for x in humidity_ratio_from_rh(np.asarray(outdoor["t"], dtype=float), rh_pct)]
    for node in raw["nodes"]:
        if node["key"] in rooms and node.get("calc_t"):
            node["calc_x"] = True
            node["x"] = outdoor["x"][0]
    return raw


def house_metrics(art, out, raw):
    t_keys, t_rows = read_series_matrix(art, out, "thermal_temperature")
    t = np.asarray(t_rows)
    out_t = np.asarray(next(n["t"] for n in raw["nodes"] if n["key"] == OUTDOOR), dtype=float)
    rooms = [k for k in t_keys if k != OUTDOOR and "エアコン" not in k and k in
             {n["key"] for n in raw["nodes"] if n.get("calc_t")}]
    winter = out_t < 10.0
    res = {
        "rooms": len(rooms),
        "room_temperature_mean_c": float(np.mean(t[:, [t_keys.index(k) for k in rooms]])),
        "room_temperature_winter_mean_c": float(np.mean(t[winter][:, [t_keys.index(k) for k in rooms]])),
    }
    a_keys, a_rows = read_series_matrix(art, out, "thermal_heat_rate_advection")
    adv = np.asarray(a_rows)
    from_out = [i for i, k in enumerate(a_keys) if k.startswith(f"advection_{OUTDOOR}->")]
    to_out = [i for i, k in enumerate(a_keys) if f"->{OUTDOOR}" in k]
    res["outdoor_advection_heat_kwh"] = float(np.sum(adv[:, from_out])) / 1000.0
    res["outdoor_advection_heat_winter_kwh"] = float(np.sum(adv[winter][:, from_out])) / 1000.0
    res["exhaust_advection_heat_kwh"] = float(np.sum(adv[:, to_out])) / 1000.0
    s_keys, s_rows = read_series_matrix(art, out, "aircon_sensible_heat")
    if s_keys:
        s = np.asarray(s_rows)
        p = np.asarray(read_series_matrix(art, out, "aircon_power")[1])
        modes = {a["key"]: np.asarray(a["mode"]) for a in raw["aircon"]}
        mode = np.stack([modes[k] for k in s_keys], axis=1)
        for name, code in (("heating", AC_MODE_HEATING), ("cooling", AC_MODE_COOLING)):
            res[f"aircon_sensible_{name}_kwh"] = float(np.sum(s[mode == code])) / 1000.0
            res[f"aircon_power_{name}_kwh"] = float(np.sum(p[mode == code])) / 1000.0
        res["aircon_power_kwh"] = float(np.sum(p)) / 1000.0
    x_keys, x_rows = read_series_matrix(art, out, "humidity_x")
    if x_keys:
        x = np.asarray(x_rows)
        out_x = np.asarray(next(n["x"] for n in raw["nodes"] if n["key"] == OUTDOOR), dtype=float)
        humid = {n["key"] for n in raw["nodes"] if n.get("calc_x")}
        idx = [x_keys.index(k) for k in rooms if k in x_keys and k in humid]
        ratio = x[:, idx] / out_x[:, None]
        res["humidity_rooms"] = len(idx)
        res["room_x_over_outdoor_x_winter_mean"] = float(np.mean(ratio[winter]))
        res["room_x_over_outdoor_x_annual_mean"] = float(np.mean(ratio))
        res["room_x_mean"] = float(np.mean(x[:, idx]))
    return res, t, t_keys


def measure_house(base_solver, experiment_solver):
    runs = []
    plans = [
        ("ac4", "base", base_solver, None),
        ("ac4", "experiment_unset", experiment_solver, None),
        ("ac4", "heat", experiment_solver, "heat"),
        ("free_running", "base", base_solver, None),
        ("free_running", "heat", experiment_solver, "heat"),
        ("ac4_humid", "base", base_solver, None),
        ("ac4_humid", "heat", experiment_solver, "heat"),
        ("ac4_humid", "all", experiment_solver, "all"),
    ]
    temps = {}
    for case, label, solver, env_value in plans:
        raw = load_json(HOUSE_INPUTS["ac4" if case == "ac4_humid" else case])
        if case == "ac4_humid":
            raw = humid_variant(raw)
        cfg = build_config(raw, output_path=None)
        cfg["simulation"].setdefault("log", {})["verbosity"] = 0
        out, art = run_solver(cfg, f"adv155_{case}_{label}", solver, env_value)
        metrics, t, t_keys = house_metrics(art, out, raw)
        row = {"case": case, "label": label, "env": env_value,
               "input_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
               "solver_sha256": hashlib.sha256(Path(solver).read_bytes()).hexdigest(), **metrics}
        ref = temps.get(case)
        if ref is not None:
            row["max_abs_room_temperature_change_vs_base_k"] = float(np.max(np.abs(t - ref)))
        else:
            temps[case] = t
        runs.append(row)
        print(json.dumps({k: row[k] for k in row if not k.endswith("sha256")}, ensure_ascii=False), flush=True)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solver", type=Path, required=True, help="unchanged solver")
    parser.add_argument("--experiment-solver", type=Path, help="solver built with the experiment patch")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    report = {
        "issue": 155,
        "date": date.today().isoformat(),
        "commit": commit,
        "solver_sha256": hashlib.sha256(args.solver.read_bytes()).hexdigest(),
        "constants": {"P": P_STD, "R": R_DRY, "g": G, "rho0": RHO0, "cp": CP_AIR, "linear_limit_pa": LINEAR_LIMIT},
    }
    with tempfile.TemporaryDirectory() as tmp:
        sr.BASE_DIR = Path(tmp)
        report["ventilation"] = []
        for name in VENT_INPUTS:
            rec = measure_ventilation_input(name, args.solver, Path(tmp))
            report["ventilation"].append(rec)
            print(json.dumps({"input": name, "annual": rec["annual"], "heating": rec["heating_side_dT_gt_0"]},
                             ensure_ascii=False), flush=True)
        if args.experiment_solver:
            report["experiment_solver_sha256"] = hashlib.sha256(args.experiment_solver.read_bytes()).hexdigest()
            report["house"] = measure_house(args.solver, args.experiment_solver)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
