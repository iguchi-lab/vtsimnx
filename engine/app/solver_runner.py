"""
C++ 製 VTSimNX ソルバの実行を担う薄いラッパー（facade）。

責務の実体は Issue #166 / M2 に従い分割:
- `solver_input_cache` … InputCache
- `solver_invocation` … SolverInvocation
- `solver_artifacts` … ArtifactWriter

このモジュールは既存の import / monkeypatch 面（BASE_DIR, SOLVER_EXE, run_solver 等）を維持する。
"""
from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Any
import threading

from app.solver_artifacts import (
    attach_builder_log_to_artifacts,
    attach_log_tail_to_output,
    cleanup_run_workdir,
    cleanup_work_ephemera,
    resolve_artifact_path,
    run_workdir,
    write_artifact_manifest,
)
from app.solver_artifacts import artifact_dir_completeness_score as _artifact_dir_completeness_score
from app.solver_input_cache import get_cached_input_path as _get_cached_input_path
from app.solver_input_cache import write_input_json as _write_input_json
from app.solver_input_series import series_path_for
from app.solver_invocation import invoke_solver as _invoke_solver
from app.solver_invocation import preserve_failed_run as _preserve_failed_run
from app.solver_invocation import terminate_solver

# プロジェクトルート（このファイルの親の親）を基準にパスを解決する。
BASE_DIR = Path(__file__).resolve().parent.parent
# 想定するソルバ実行ファイルのパス。トップレベル build/ を参照する。
# 絶対パスで解決して、どのディレクトリから実行しても正しく動作するようにする。
SOLVER_EXE = (BASE_DIR / "build" / "vtsimnx_solver").resolve()


def force_log_verbosity(
    config: dict[str, Any], *, debug: bool, debug_verbosity: int, default_verbosity: int = 1
) -> None:
    """
    API/CLI 共通: ログ冗長度を統制する。
    - debug=false: 明示されたverbosityを保持し、未指定時だけdefault_verbosityを使う
    - debug=true : verbosity を debug_verbosity まで引き上げ（既に高い場合は維持）
    """
    sim = config.get("simulation")
    if not isinstance(sim, dict):
        sim = {}
        config["simulation"] = sim
    log = sim.get("log")
    if not isinstance(log, dict):
        log = {}
        sim["log"] = log

    if debug:
        try:
            current = int(log.get("verbosity", 0))
        except Exception:
            current = 0
        log["verbosity"] = max(current, int(debug_verbosity))
    else:
        log.setdefault("verbosity", int(default_verbosity))


def set_log_verbosity(config: dict[str, Any], verbosity: int) -> None:
    """API/CLI 共通: verbosity を明示的にセットする。"""
    sim = config.get("simulation")
    if not isinstance(sim, dict):
        sim = {}
        config["simulation"] = sim
    log = sim.get("log")
    if not isinstance(log, dict):
        log = {}
        sim["log"] = log
    log["verbosity"] = int(verbosity)


def run_solver(
    input_data: dict[str, Any],
    *,
    run_id: str | None = None,
    write_manifest: bool = True,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """
    入力辞書を一時 JSON ファイルに書き出して C++ ソルバを実行し、
    生成された出力 JSON を辞書として返す。

    処理の流れ:
        1. `work/runs/{run_id}/` に input/output を作成
        2. ソルバを subprocess で起動（カレントは run 専用ディレクトリ）
        3. output JSON を読み取って Python の辞書にして返却
    """
    shared_work = BASE_DIR / "work"
    shared_work.mkdir(exist_ok=True)

    run_id = run_id or uuid.uuid4().hex
    run_dir = run_workdir(run_id)
    output_path = run_dir / f"output.{run_id}.json"

    from app.settings import get_settings

    cfg = get_settings()
    keep_run_files = cfg.keep_run_files
    pretty_input = cfg.pretty_input
    use_input_cache = cfg.input_cache
    binary_series = cfg.input_series == "binary"

    cached_input = False
    if use_input_cache:
        input_path = _get_cached_input_path(
            shared_work, input_data, pretty=pretty_input, binary_series=binary_series
        )
        cached_input = True
    else:
        input_path = run_dir / f"input.{run_id}.json"
        _write_input_json(
            input_data,
            path=input_path,
            pretty=pretty_input,
            sort_keys=False,
            binary_series=binary_series,
        )
    series_path = series_path_for(input_path) if binary_series else None

    # KEEP_RUN_FILES や run_id 再利用時に残った成功 JSON を誤読しないよう、起動前に削除する
    if output_path.exists():
        try:
            output_path.unlink()
        except OSError:
            logging.getLogger(__name__).warning(
                "Failed to remove stale solver output before invoke: %s", output_path
            )

    failure_reason = "solver did not return a valid result"
    try:
        _invoke_solver(
            input_path,
            output_path,
            cwd=run_dir,
            run_id=run_id,
            cancel_event=cancel_event,
        )

        with output_path.open("r", encoding="utf-8") as f:
            output_data = json.load(f)
        if output_data.get("status") == "ok" and not output_data.get("error"):
            failure_reason = ""
        else:
            failure_reason = str(
                output_data.get("error_code") or output_data.get("error") or failure_reason
            )
    except Exception as exc:
        failure_reason = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if failure_reason:
            try:
                _preserve_failed_run(input_path, run_dir, failure_reason)
            except Exception:
                logging.getLogger(__name__).exception(
                    "Failed to preserve solver replay: %s", run_id
                )
        if not keep_run_files:
            for path in (input_path, series_path):
                try:
                    if (not cached_input) and path is not None and path.exists():
                        path.unlink()
                except Exception:
                    pass
            try:
                if output_path.exists():
                    output_path.unlink()
            except Exception:
                pass

    if write_manifest:
        try:
            write_artifact_manifest(output_data)
        except Exception:
            pass

    return output_data


__all__ = [
    "BASE_DIR",
    "SOLVER_EXE",
    "_artifact_dir_completeness_score",
    "attach_builder_log_to_artifacts",
    "attach_log_tail_to_output",
    "cleanup_run_workdir",
    "cleanup_work_ephemera",
    "force_log_verbosity",
    "resolve_artifact_path",
    "run_solver",
    "run_workdir",
    "set_log_verbosity",
    "terminate_solver",
    "write_artifact_manifest",
]
