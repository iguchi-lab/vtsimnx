"""2 つのソルバに同じ入力を渡し、計算の成否・結果・速さの違いを Markdown にまとめる。

CI（compare-results ジョブ）では、PR の前後のソルバを比べる。手元でも使える。

    # 1. テストが使う入力を記録する（record で作った実行ファイルをソルバとして使う）
    python engine/tools/compare_solvers.py record --solver engine/build/vtsimnx_solver --cases /tmp/cases
    (cd engine && python -m pytest tests_py -m "not perf")
    python engine/tools/compare_solvers.py restore --solver engine/build/vtsimnx_solver
    # 2. 住宅1棟などの入力を作る
    python engine/tools/compare_solvers.py houses --cases /tmp/cases
    # 3. 比べる
    python engine/tools/compare_solvers.py compare --cases /tmp/cases --base OLD --head NEW --report report.md

JSONと外部時系列が同じ場合も、明示されたβ設定は既定の比較に加えて個別に再生する。
Markdownは差の上位15件まで。標準出力の solver-diff 行に全変更ケースを記録する。
終了コードは、計算できていたものが計算できなくなった場合だけ 1。結果の違いは合否にせず、報告する。
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import gzip
import hashlib
import copy
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TEST_JSON = ROOT / "engine/app/test_json"
HOURS = 8760
TIMEOUT_S = 600

# 出力の系列を単位でまとめる。先頭が一致したものに入れ、残りは「その他」とする。
GROUPS = (
    ("温度 [K]", ("thermal.temperature", "aircon.temperature_unmet")),
    ("熱量・電力 [W]", ("aircon.sensible_heat", "aircon.latent_heat", "aircon.power", "aircon.reheat",
                  "thermal.heat_rate", "hrv.", "humidity.flux")),
    ("風量 [m³/s]", ("vent.flow_rate",)),
    ("その他", ("",)),
)


# ---------------------------------------------------------------- 入力の記録

# Never record or restore arbitrary environment variables.
BETA_KEYS = (
    "COUPLING", "HVAC_CONSTRAINTS", "DUCT_NEWTON",
    "DUCT_MIN_SPEED", "DUCT_CYCLING", "COIL_MOISTURE",
    "ROOM_CONDENSATION",
)
RETIRED_KEYS = ("MOIST_PT", "DUCT_HEATING_RESTART", "DUCT_HEATING_LIMIT", "DUCT_COOLING_LIMIT", "DUCT_EARLY_STOP")
MODES = ("0", "newton", "newton_direct", "sequential_hvac",
         "newton_hvac", "auto_hvac", "newton_moist_coupled", "moist_sequential")


DUCT_LIMITS = ("heating", "cooling", "both")


def normalize_duct_flags(flags: dict[str, str]) -> None:
    """Translate archived .mode files for solvers supporting compact duct modes."""
    if flags.pop("DUCT_HEATING_RESTART", "0") == "1" and flags.get("DUCT_MIN_SPEED") != "0":
        flags["DUCT_MIN_SPEED"] = "restart" if "DUCT_MIN_SPEED" in flags else "moist_restart"
    if flags.pop("DUCT_EARLY_STOP", "0") == "1":
        raise ValueError("DUCT_EARLY_STOP=1 requires the original experimental solver")
    heat = flags.pop("DUCT_HEATING_LIMIT", None)
    cool = flags.pop("DUCT_COOLING_LIMIT", None)
    if heat is None and cool is None:
        return
    # Even a lone explicit zero used to leave standard duct control.
    if flags.setdefault("DUCT_NEWTON", "0") == "1":
        flags["DUCT_NEWTON"] = {("1", "1"): "both", ("1", "0"): "heating",
                                ("0", "1"): "cooling"}.get((heat or "0", cool or "0"), "1")


def normalize_moist_flag(flags: dict[str, str]) -> None:
    # The former independent flag only applied when COUPLING was absent.
    moist = flags.pop("MOIST_PT", None)
    if moist == "0":
        flags.setdefault("COUPLING", "moist_sequential")


def allowed_modes(key: str) -> tuple[str, ...]:
    if key == "COUPLING":
        return MODES
    if key == "DUCT_NEWTON":
        return ("0", "1", *DUCT_LIMITS)
    if key == "DUCT_MIN_SPEED":
        return ("0", "1", "restart", "moist_restart")
    if key == "MOIST_PT":
        return ("0", "newton_moist_coupled")
    return ("0", "1")


def recorder_flags() -> str:
    statements = []
    for key in BETA_KEYS:
        allowed = "|".join(allowed_modes(key))
        var = f'"$VTSIMNX_BETA_{key}"'
        statements.append(f"case {var} in {allowed}) echo {key}={var} ;; esac")
    return "\n".join(statements)


RECORDER = """#!/bin/sh
# compare_solvers.py record が置いた記録用の入口。入力を控えてから本物のソルバを呼ぶ。
cases={cases}
series="${{1%.json}}.series.f64.bin"
id=$( (sha256sum < "$1"; if [ -e "$series" ]; then sha256sum < "$series"; fi) | sha256sum | cut -d" " -f1)
if [ -n "$id" ] && [ ! -e "$cases/$id.json" ]; then
    cp "$1" "$cases/$id.json.$$" && mv "$cases/$id.json.$$" "$cases/$id.json"
    if [ -e "$series" ]; then cp "$series" "$cases/$id.series.f64.bin"; fi
    printf '%s\\n' "$PYTEST_CURRENT_TEST" > "$cases/$id.name"
fi
# One default replay per input, plus one per explicit beta configuration.
flags=$({flags})
if [ -n "$flags" ]; then
    variant=$(printf '%s' "$flags" | sha256sum | cut -c1-16)
    printf '%s\\n' "$flags" > "$cases/$id.$variant.mode"
    printf '%s\\n' "$PYTEST_CURRENT_TEST" > "$cases/$id.$variant.name"
fi
exec {real} "$@"
"""


def real_path(solver: Path) -> Path:
    return solver.with_name(solver.name + ".real")


def record(solver: Path, cases: Path) -> None:
    solver, cases = solver.resolve(), cases.resolve()
    cases.mkdir(parents=True, exist_ok=True)
    real = real_path(solver)
    if real.exists():
        raise SystemExit(f"{real} があります。先に restore してください。")
    solver.rename(real)
    solver.write_text(RECORDER.format(flags=recorder_flags(), cases=shlex.quote(str(cases)), real=shlex.quote(str(real))),
                      encoding="utf-8")
    solver.chmod(0o755)


def restore(solver: Path) -> None:
    real = real_path(solver.resolve())
    if real.exists():
        real.replace(solver.resolve())


# ---------------------------------------------------------------- 住宅1棟などの入力

def load(path: Path) -> dict:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def window(config: dict, start: int, count: int) -> dict:
    """年間の時系列から start 時間目以降の count 時間を取り出す。負の start は前年の同じ年次系列を参照する。助走は付けない。"""
    if not (-HOURS <= start < HOURS and 0 < count <= HOURS and start + count <= HOURS):
        raise ValueError("window must fit within one year of hourly samples")
    offset = start % HOURS
    overflow = max(0, offset + count - HOURS)

    def cut(value):
        if isinstance(value, dict):
            return {k: cut(v) for k, v in value.items()}
        if isinstance(value, list):
            if len(value) == HOURS and not isinstance(value[0], (dict, list)):
                part = value[offset:offset + count]
                return part + value[:overflow] if overflow else part
            return [cut(v) for v in value]
        return value

    out = cut(config)
    first = np.datetime64(config["simulation"]["index"]["start"].replace(" ", "T"), "s")
    stamp = [str(first + np.timedelta64(3600 * h, "s")).replace("T", " ") for h in (start, start + count - 1)]
    out["simulation"]["index"].update(start=stamp[0], end=stamp[1], length=count)
    out["simulation"].pop("warmup", None)
    return out


def synthetic_weather():
    """東京に似せた合成気象。気象データを配布せずに、全館空調の住宅を動かすためのもの。"""
    import pandas as pd

    rng = np.random.default_rng(1)
    hour = np.arange(HOURS)
    day = hour / 24

    def noise(scale, keep):
        step = rng.normal(size=HOURS) * np.sqrt(1 - keep * keep)
        out = np.zeros(HOURS)
        for i in range(1, HOURS):
            out[i] = keep * out[i - 1] + step[i]
        return scale * out

    season = np.cos(2 * np.pi * (day - 25) / 365)
    temp = 16 - 11 * season + 3.5 * np.cos(2 * np.pi * (hour % 24 - 14) / 24) + noise(2.2, 0.97)
    saturated = 610.94 * np.exp(17.625 * temp / (temp + 243.04))
    vapor = np.clip(62 - 12 * season + noise(13, 0.95), 25, 97) / 100 * saturated
    declination = np.radians(23.45 * np.sin(2 * np.pi * (day + 284) / 365))
    latitude = np.radians(35.7)
    height = np.clip(np.sin(latitude) * np.sin(declination) + np.cos(latitude) * np.cos(declination)
                     * np.cos(np.radians(15 * (hour % 24 - 12))), 0, None)
    clear = 1 / (1 + np.exp(-noise(1.5, 0.95)))
    return pd.DataFrame({
        "外気温": temp,
        "外気絶対湿度": 622 * vapor / (101325 - vapor),
        "直達日射量": np.where(height > 0.02, 850 * clear * np.exp(-0.15 / np.maximum(height, 0.05)), 0),
        "水平面拡散日射量": height * (120 + 180 * (1 - clear)),
        "夜間放射量": 40 + 60 * clear,
        "風速": np.abs(2.8 + noise(1.6, 0.85)),
        "風向": (np.round(8 + 6 * season + noise(3, 0.8)).astype(int) - 1) % 16 + 1,
    }, index=pd.date_range("2026-01-01", periods=HOURS, freq="h"))


def with_humidity_control(config: dict, mode: str) -> dict:
    """標準住宅（エアコン4台）に、湿度の計算と湿度制御を加える。"""
    hour = np.arange(len(config["aircon"][0]["mode"]))
    outdoor_x = (0.0165 + 0.0015 * np.sin(2 * np.pi * hour / 96)).tolist()
    for node in config["nodes"]:
        if node["key"] == "外部":
            node["x"] = outdoor_x
        elif node.get("calc_t"):
            # 体積は熱容量に見合う大きさまで（空気の熱容量は約 1,210 J/(m³·K)）。
            node.update(calc_x=True, x=0.012, v=min(40.0, 0.9 * node["thermal_mass"] / 1210))
    for unit in config["aircon"]:
        unit.update(control_mode=mode, pre_rh=55.0, max_overcooling=2.0)
        unit["ac_spec"]["latent_method"] = "ideal_coil"
    config["simulation"].setdefault("coupling", {})["moisture_enabled"] = True
    return config


def house_inputs() -> dict[str, dict]:
    """名前 → 組み立て前の入力。"""
    import vtsimnx as vt
    from vtsimnx.utils.jsonable import to_jsonable

    sys.path.insert(0, str(ROOT / "examples"))
    import standard_house_05p as central

    ac4 = load(TEST_JSON / "vs_simheat_8760.json.gz")
    summer = window(ac4, 4800, 480)
    weather = synthetic_weather()
    original, vt.read_hasp = vt.read_hasp, lambda _path: weather.copy()
    try:
        duct = central.build_input_data(Path("synthetic"))
    finally:
        vt.read_hasp = original

    # 全館空調を個別エアコン4台に替え、LD の暖房能力を小さくして上限に当てる。
    house = vt.standard_house
    weak = json.loads(json.dumps(duct))
    ground = [n for n in weak["nodes"] if n["key"] == "地下1m"]
    weak["nodes"] = to_jsonable(house.gap_nodes(
        weather["外気温"], weather["外気絶対湿度"] / 1000, central.facade_pressures(weather),
        central_air=False)) + ground
    weak["ventilation_branches"] = to_jsonable(house.gap_network(1, central_air=False))
    weak["heat_recovery_vent"] = []
    weak["aircon"] = to_jsonable(house.aircon["ac4"])
    for unit in weak["aircon"]:
        if unit["key"] == "LDエアコン":
            unit["ac_spec"]["Q"]["heating"] = {"rtd": 1.4, "max": 1.5}

    moist_summer = window(duct, 4800, 400)
    moist_summer["simulation"].setdefault("coupling", {}).update(
        moisture_enabled=True, moist_enthalpy_enabled=True)
    return {
        "標準住宅 エアコン4台・年間": ac4,
        "標準住宅 空調なし・年間": load(TEST_JSON / "vs_simheat_8760_free_running.json.gz"),
        "標準住宅 湿度優先・夏480h": with_humidity_control(json.loads(json.dumps(summer)), "humidity_priority"),
        "標準住宅 温湿度同時・夏480h": with_humidity_control(json.loads(json.dumps(summer)), "temperature_humidity"),
        "全館空調 冬400h（合成気象）": window(duct, 24, 400),
        "全館空調 夏400h（合成気象）": window(duct, 4800, 400),
        "全館空調 夏400h・湿りエンタルピー（合成気象）": moist_summer,
        "個別暖房 能力不足・冬480h（合成気象）": window(weak, 24, 480),
        "換気回路網 多数室・年間": load(TEST_JSON / "multinode_236_year.json"),
        "換気回路網 1節点・年間": load(TEST_JSON / "onenode_239_year.json"),
        "換気回路網 1節点＋ファン・年間": load(TEST_JSON / "onenode_fan_236_year.json"),
    }


def comparison_inputs():
    """Keep cold starts and add a matched summer pair with initialized storage."""
    sys.path[:0] = [str(ROOT), str(ROOT / "engine")]
    from app.builder import build_config

    for name, raw in house_inputs().items():
        built = build_config(raw, output_path=None)
        built["simulation"].setdefault("log", {})["verbosity"] = 0
        yield name, built
        if name.startswith("全館空調 夏400h"):
            # Initialize only material storage, never room air or boundary data.
            # This is a sensitivity case, not a periodic steady-state solution.
            initialized = copy.deepcopy(built)
            materials = [n for n in initialized["nodes"] if n.get("subtype") == "moisture"]
            if not materials:
                raise ValueError(f"{name} has no moisture storage nodes")
            for node in materials:
                node["x"] = 0.012
            yield name + "・材料初期12 g/kg(DA)", initialized


def houses(cases: Path) -> None:
    cases.mkdir(parents=True, exist_ok=True)
    for number, (name, built) in enumerate(comparison_inputs()):
        stem = f"house-{number:02d}"
        (cases / f"{stem}.json").write_text(json.dumps(built, ensure_ascii=False), encoding="utf-8")
        (cases / f"{stem}.name").write_text(name + "\n", encoding="utf-8")
        print(name)


# ---------------------------------------------------------------- 実行と比較

@dataclass
class Run:
    ok: bool
    error: str = ""
    seconds: float = 0.0
    iterations: int | None = None
    series: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class Result:
    name: str
    house: bool
    base: Run
    head: Run
    # 単位の区分 → 最大の差。差がなければ 0
    differences: dict[str, float] = field(default_factory=dict)
    changed: list[str] = field(default_factory=list)
    energy_percent: float | None = None
    input_id: str = ""


def run_solver(solver: Path, case: Path, env: dict[str, str] | None = None) -> Run:
    with tempfile.TemporaryDirectory(prefix="compare-") as tmp:
        work = Path(tmp)
        source = work / "input.json"
        shutil.copy(case, source)
        sidecar = case.with_name(case.stem + ".series.f64.bin")
        if sidecar.exists():
            shutil.copy(sidecar, work / "input.series.f64.bin")
        started = time.perf_counter()
        try:
            done = subprocess.run([str(solver), "input.json", "output.json"], cwd=work, env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return Run(False, f"{TIMEOUT_S} 秒で打ち切り")
        seconds = time.perf_counter() - started
        try:
            output = json.loads((work / "output.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return Run(False, f"出力なし（終了コード {done.returncode}）", seconds)
        if output.get("status") != "ok":
            return Run(False, str(output.get("error_code") or output.get("error") or "error")[:120], seconds)
        series = {p.name.removesuffix(".f32.bin"): np.fromfile(p, dtype="<f4").astype(float)
                  for p in work.rglob("*.f32.bin")}
        return Run(True, "", seconds, (output.get("metrics") or {}).get("coupled_iterations"), series)


def group_of(series: str) -> str:
    return next(label for label, prefixes in GROUPS if series.startswith(prefixes))


def largest_difference(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """最大の差。形が違う、片方だけが有限でない、は無限大とする。"""
    if a is None or b is None or a.shape != b.shape:
        return float("inf")
    both_bad = ~np.isfinite(a) & ~np.isfinite(b)
    with np.errstate(invalid="ignore"):
        gap = np.abs(a - b)
    gap[both_bad] = 0.0
    gap[~np.isfinite(gap)] = np.inf
    return float(gap.max()) if gap.size else 0.0


def replay_environment(solver: Path, env: dict[str, str]) -> dict[str, str]:
    """Translate compact modes for binaries with the old provenance keys."""
    coupling, moist = "VTSIMNX_BETA_COUPLING", "VTSIMNX_BETA_MOIST_PT"
    if env.get(coupling) == "moist_sequential" and moist.encode() in solver.read_bytes():
        env = {**env, moist: "0"}
        env.pop(coupling)
    speed = "VTSIMNX_BETA_DUCT_MIN_SPEED"
    restart = "VTSIMNX_BETA_DUCT_HEATING_RESTART"
    mode = env.get(speed)
    if mode not in ("restart", "moist_restart") or restart.encode() not in solver.read_bytes():
        return env
    legacy = env.copy()
    legacy[restart] = "1"
    if mode == "restart":
        legacy[speed] = "1"
    else:
        legacy.pop(speed)
    return legacy


def compare_case(case: Path, base: Path, head: Path) -> Result:
    label = case.with_suffix(".name")
    name = label.read_text(encoding="utf-8").strip() if label.exists() else ""
    case_id = case.stem.split(".")[0] if case.suffix == ".mode" else case.stem
    # A default replay must not inherit solver switches from the caller.
    env = os.environ.copy()
    for key in BETA_KEYS + RETIRED_KEYS:
        env.pop("VTSIMNX_BETA_" + key, None)
    if case.suffix == ".mode":
        flags = case.read_text(encoding="utf-8").splitlines()
        settings: dict[str, str] = {}
        for option in flags:
            key, value = option.split("=", 1)
            if key not in BETA_KEYS + RETIRED_KEYS or value not in allowed_modes(key):
                raise ValueError(f"Invalid beta option in {case.name}")
            settings[key] = value
        normalize_moist_flag(settings)
        normalize_duct_flags(settings)
        env.update({"VTSIMNX_BETA_" + k: v for k, v in settings.items()})
        case = case.with_name(case_id + ".json")
        name = f"{(name or case.stem).removesuffix(' (call)')} [{', '.join(flags)}]"
    result = Result(name or case.stem, case.stem.startswith("house-"),
                    run_solver(base, case, replay_environment(base, env)),
                    run_solver(head, case, replay_environment(head, env)), input_id=case_id)
    if result.base.ok and result.head.ok:
        for key in sorted(result.base.series.keys() | result.head.series.keys()):
            gap = largest_difference(result.base.series.get(key), result.head.series.get(key))
            if gap > 0:
                result.changed.append(key)
                group = group_of(key)
                result.differences[group] = max(gap, result.differences.get(group, 0.0))
        before = result.base.series.get("aircon.power")
        after = result.head.series.get("aircon.power")
        if before is not None and after is not None and before.sum() > 0:
            result.energy_percent = 100 * (after.sum() / before.sum() - 1)
    result.base.series = {}
    result.head.series = {}
    return result


def compare(cases: Path, base: Path, head: Path, jobs: int) -> list[Result]:
    files = sorted(cases.glob("*.json")) + sorted(cases.glob("*.mode"))
    if not files:
        raise SystemExit(f"{cases} に入力がありません。")
    with ThreadPoolExecutor(jobs) as pool:
        tests = list(pool.map(lambda f: compare_case(f, base, head),
                              [f for f in files if not f.stem.startswith("house-")]))
    # 時間も報告するので、住宅の計算は1件ずつ流す。
    return [compare_case(f, base, head) for f in files if f.stem.startswith("house-")] + tests


# ---------------------------------------------------------------- 報告

def number(value: float | None) -> str:
    if value is None:
        return "—"
    if value == 0:
        return "0"
    return "比較不可" if np.isinf(value) else f"{value:.2g}"


def short(name: str) -> str:
    """pytest の表示名から、ファイルの場所と段階を除く。"""
    return name.split("::", 1)[-1].removesuffix(" (call)").removesuffix(" (setup)").replace("|", "\\|")


def summarize(results: list[Result]) -> tuple[str, bool]:
    """(Markdown, 計算できなくなったものがあるか)"""
    broken = [r for r in results if r.base.ok and not r.head.ok]
    repaired = [r for r in results if not r.base.ok and r.head.ok]
    changed = [r for r in results if r.changed]
    houses_ = [r for r in results if r.house]
    tests = [r for r in results if not r.house]
    if broken:
        verdict = f"❌ 計算できなくなったものが {len(broken)} 件あります"
    elif changed:
        verdict = f"⚠️ 結果が変わります（{len(results)} 件中 {len(changed)} 件）"
    else:
        same = sum(1 for r in results if r.base.ok and r.head.ok)
        rest = len(results) - same - len(repaired)
        verdict = f"✅ 結果は変わりません（{same} 件が完全一致" + (
            f"、{rest} 件は前後とも計算エラー）" if rest else "）")
    lines = ["## 計算結果の比較（変更前 → 変更後）", "", f"**{verdict}**", ""]

    if broken:
        lines += ["### 計算できなくなったもの", ""]
        lines += [f"- {short(r.name)}：{r.head.error}" for r in broken[:20]]
        if len(broken) > 20:
            lines.append(f"- ほか {len(broken) - 20} 件")
        lines.append("")
    if repaired:
        lines += [f"計算できるようになったもの：{len(repaired)} 件", ""]

    if houses_:
        lines += ["### 住宅1棟などの計算", "",
                  "| 計算 | 温度の最大差 [K] | 熱量・電力の最大差 [W] | 電力量の差 | 反復 | 時間 [s] |",
                  "|---|---|---|---|---|---|"]
        for r in houses_:
            if not (r.base.ok and r.head.ok):
                state = f"{r.base.error or '成功'} → {r.head.error or '成功'}"
                lines.append(f"| {r.name} | {state} | | | | |")
                continue
            if r.energy_percent is None:
                energy = "—"
            elif r.energy_percent == 0:
                energy = "0"
            elif abs(r.energy_percent) < 0.001:
                energy = "0.001 % 未満"
            else:
                energy = f"{r.energy_percent:+.3f} %"
            steps = (f"{r.base.iterations:,}" if r.base.iterations == r.head.iterations
                     else f"{r.base.iterations:,} → {r.head.iterations:,}") if r.base.iterations else "—"
            lines.append(f"| {r.name} | {number(r.differences.get(GROUPS[0][0], 0.0))} "
                         f"| {number(r.differences.get(GROUPS[1][0], 0.0))} | {energy} | {steps} "
                         f"| {r.base.seconds:.1f} → {r.head.seconds:.1f} |")
        lines += ["", "温度は吹出口などを含む全節点の最大差です。時間は1回の計測で、共用のサーバーなので1〜2割ほどばらつきます。", ""]

    if tests:
        moved = [r for r in tests if r.changed]
        lines += ["### テストが使う入力", "",
                  f"{len(tests)} 件中、完全一致 {sum(1 for r in tests if not r.changed and r.base.ok and r.head.ok)} 件、"
                  f"結果が変わったもの {len(moved)} 件、前後とも計算エラー（想定どおりのものを含む） "
                  f"{sum(1 for r in tests if not r.base.ok and not r.head.ok)} 件。", ""]
        if moved:
            labels = [label for label, _ in GROUPS]
            lines += ["<details><summary>差の大きいもの（熱量・電力の順に最大15件）</summary>", "",
                      "| テスト | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
            moved.sort(key=lambda r: [-r.differences.get(k, 0.0) for k in (labels[1], *labels)])
            for r in moved[:15]:
                cells = " | ".join(number(r.differences.get(k, 0.0)) for k in labels)
                lines.append(f"| {short(r.name)} | {cells} |")
            lines += ["", "</details>", ""]
    return "\n".join(lines), bool(broken)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("record", "restore", "houses", "compare"):
        sub = commands.add_parser(name)
        if name in ("record", "restore"):
            sub.add_argument("--solver", type=Path, required=True)
        if name != "restore":
            sub.add_argument("--cases", type=Path, required=True)
        if name == "compare":
            sub.add_argument("--base", type=Path, required=True, help="変更前のソルバ")
            sub.add_argument("--head", type=Path, required=True, help="変更後のソルバ")
            sub.add_argument("--report", type=Path, help="Markdown の出力先")
            sub.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    if args.command == "record":
        record(args.solver, args.cases)
    elif args.command == "restore":
        restore(args.solver)
    elif args.command == "houses":
        houses(args.cases)
    else:
        results = compare(args.cases, args.base.resolve(), args.head.resolve(), args.jobs)
        report, failed = summarize(results)
        for role, path in (("base", args.base), ("head", args.head)):
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            print(f"solver-sha256 {role} {digest.hexdigest()}")
        print(report)
        for r in results:
            if r.changed:
                gaps = {k: v if np.isfinite(v) else None for k, v in r.differences.items()}
                print("solver-diff", json.dumps([r.input_id, r.name, r.changed, gaps], ensure_ascii=False, allow_nan=False))
        if args.report:
            args.report.write_text(report + "\n", encoding="utf-8")
        return int(failed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
