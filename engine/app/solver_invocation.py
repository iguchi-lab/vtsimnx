"""SolverInvocation: C++ ソルバ subprocess 起動とキャンセル（Issue #166 / M2）。"""
from __future__ import annotations

import logging
import subprocess
import threading
import time as time_mod
from pathlib import Path

_ACTIVE_SOLVERS: dict[str, subprocess.Popen] = {}
_ACTIVE_SOLVERS_LOCK = threading.Lock()


def _solver_exe() -> Path:
    # テストが monkeypatch.setattr(sr, "SOLVER_EXE", ...) するため facade 経由で読む
    from app import solver_runner as sr

    return Path(sr.SOLVER_EXE)


def terminate_solver(run_id: str) -> bool:
    """実行中の solver 子プロセスを terminate する。"""
    with _ACTIVE_SOLVERS_LOCK:
        proc = _ACTIVE_SOLVERS.get(run_id)
    if proc is None:
        return False
    try:
        proc.terminate()
        return True
    except Exception:
        return False


def invoke_solver(
    input_path: Path,
    output_path: Path,
    cwd: Path,
    *,
    run_id: str | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    """
    共通のソルバ実行ロジック。
    環境変数 VTSIMNX_SOLVER_TIMEOUT（秒・正の整数）を設定すると、その秒数で打ち切る。
    未設定または 0 の場合はタイムアウトなし（`app.settings`）。
    """
    from app.settings import get_settings

    timeout_s = get_settings().solver_timeout_sec
    solver_exe = _solver_exe()

    proc = subprocess.Popen(
        [str(solver_exe), str(input_path), str(output_path)],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if run_id:
        with _ACTIVE_SOLVERS_LOCK:
            _ACTIVE_SOLVERS[run_id] = proc

    stdout = ""
    stderr = ""
    t0 = time_mod.perf_counter()
    try:
        while True:
            try:
                stdout, stderr = proc.communicate(timeout=0.5)
                break
            except subprocess.TimeoutExpired as cause:
                if cancel_event is not None and cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        proc.kill()
                    from app.cancellation import SimulationCancelled

                    raise SimulationCancelled("solver cancelled") from cause
                if timeout_s is not None and (time_mod.perf_counter() - t0) >= timeout_s:
                    proc.kill()
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        pass
                    raise RuntimeError(
                        f"solver timed out after {timeout_s}s. "
                        "Increase VTSIMNX_SOLVER_TIMEOUT or optimize the run."
                    ) from cause
    finally:
        if run_id:
            with _ACTIVE_SOLVERS_LOCK:
                _ACTIVE_SOLVERS.pop(run_id, None)

    if proc.returncode != 0:
        if output_path.exists():
            return
        raise RuntimeError(
            f"solver failed: {proc.returncode}\n"
            f"stdout: {stdout}\n"
            f"stderr: {stderr}"
        )

    if not output_path.exists():
        raise RuntimeError(f"solver did not produce output file: {output_path}")


def preserve_failed_run(input_path: Path, run_dir: Path, reason: str) -> None:
    """Local-only replay bundle; never place input in public download aliases."""
    import gzip
    import json
    import shutil
    from datetime import datetime, timezone

    from app.solver_input_cache import sha256_file
    from app.solver_input_series import series_path_for

    solver_exe = _solver_exe()
    replay = run_dir / "replay"
    replay.mkdir(exist_ok=True)
    with input_path.open("rb") as source, gzip.open(replay / "input.json.gz", "wb") as target:
        shutil.copyfileobj(source, target)
    metadata = {
        "format_version": 1,
        "run_id": run_dir.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
        "input_sha256": sha256_file(input_path),
        "solver_path": str(solver_exe),
        "solver_sha256": sha256_file(solver_exe) if solver_exe.is_file() else None,
    }
    series_path = series_path_for(input_path)
    if series_path.is_file():
        with series_path.open("rb") as source, gzip.open(replay / "input.series.f64.bin.gz", "wb") as target:
            shutil.copyfileobj(source, target)
        metadata["input_series_sha256"] = sha256_file(series_path)
    (replay / "replay.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logging.getLogger(__name__).debug("preserved failed run replay under %s", replay)
