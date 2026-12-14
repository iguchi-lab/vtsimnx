"""ArtifactWriter: work 成果物の解決・manifest・ログ添付・掃除（Issue #166 / M2）。"""
from __future__ import annotations

import json
import logging
import shutil
import time as time_mod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _base_dir() -> Path:
    # テストが monkeypatch.setattr(sr, "BASE_DIR", ...) するため facade 経由で読む
    from app import solver_runner as sr

    return Path(sr.BASE_DIR)


def run_workdir(run_id: str) -> Path:
    """1 run 専用の作業ディレクトリ: work/runs/{run_id}/"""
    rid = (run_id or "").strip()
    if not rid or "/" in rid or "\\" in rid or ".." in rid:
        raise ValueError(f"invalid run_id: {run_id!r}")
    path = _base_dir() / "work" / "runs" / rid
    path.mkdir(parents=True, exist_ok=True)
    return path


def artifact_dir_completeness_score(path: Path) -> int:
    """solver 成果物が揃っているディレクトリを優先するための簡易スコア。"""
    score = 0
    try:
        if (path / "schema.json").is_file():
            score += 100
        if (path / "solver.log").is_file():
            score += 50
        score += sum(1 for _ in path.glob("*.f32.bin"))
    except OSError:
        return 0
    return score


def resolve_artifact_path(artifact_dir: str) -> Path | None:
    """
    artifact_dir（basename）を work/ 直下または work/runs/*/ 配下から解決する。

    同名ディレクトリが複数ある場合は、schema.json / solver.log / f32.bin が
    揃っている方を優先する（builder.log だけ置いた空シェルを誤選択しない）。
    """
    if not isinstance(artifact_dir, str) or not artifact_dir:
        return None
    if "/" in artifact_dir or "\\" in artifact_dir or ".." in artifact_dir:
        return None

    work_root = (_base_dir() / "work").resolve()
    candidates: list[Path] = []
    direct = (work_root / artifact_dir).resolve()
    if work_root in direct.parents and direct.is_dir():
        candidates.append(direct)

    runs_root = work_root / "runs"
    if runs_root.is_dir():
        for candidate in runs_root.glob(f"*/{artifact_dir}"):
            resolved = candidate.resolve()
            if work_root in resolved.parents and resolved.is_dir():
                candidates.append(resolved)
    if not candidates:
        return None
    return max(candidates, key=artifact_dir_completeness_score)


def artifact_dir_for_manifest_write(artifact_dir: str) -> Path | None:
    """
    manifest 書き込み用: 既存ディレクトリを優先し、無ければ work/ 直下に新規作成可能なパスを返す。
    attach_log 等は resolve_artifact_path（既存のみ）を使い、空シェル作成を避ける。
    """
    existing = resolve_artifact_path(artifact_dir)
    if existing is not None:
        return existing
    if not isinstance(artifact_dir, str) or not artifact_dir:
        return None
    if "/" in artifact_dir or "\\" in artifact_dir or ".." in artifact_dir:
        return None
    work_root = (_base_dir() / "work").resolve()
    candidate = (work_root / artifact_dir).resolve()
    if work_root not in candidate.parents:
        return None
    return candidate


def cleanup_work_ephemera(*, now: float | None = None) -> dict[str, int]:
    """
    replay / 入力キャッシュの TTL 掃除と、空になった work/runs/<id>/ の削除。

    TTL は `app.settings`（VTSIMNX_REPLAY_TTL_SEC / INPUT_CACHE_TTL_SEC）を参照。
    """
    from app.settings import get_settings

    now_ts = time_mod.time() if now is None else float(now)
    cfg = get_settings()
    replay_ttl = cfg.replay_ttl_sec
    cache_ttl = cfg.input_cache_ttl_sec
    work = _base_dir() / "work"
    deleted_replay = 0
    deleted_cache = 0
    deleted_empty_runs = 0

    runs_root = work / "runs"
    if runs_root.is_dir():
        for run_dir in list(runs_root.iterdir()):
            if not run_dir.is_dir():
                continue
            replay = run_dir / "replay"
            if replay.is_dir() and replay_ttl > 0:
                try:
                    mtime = max(
                        (p.stat().st_mtime for p in replay.rglob("*") if p.is_file()),
                        default=replay.stat().st_mtime,
                    )
                except OSError:
                    mtime = replay.stat().st_mtime
                if now_ts - mtime > replay_ttl:
                    shutil.rmtree(replay, ignore_errors=True)
                    deleted_replay += 1
            try:
                if run_dir.exists() and not any(run_dir.rglob("*")):
                    run_dir.rmdir()
                    deleted_empty_runs += 1
                elif run_dir.exists():
                    for path in sorted(run_dir.rglob("*"), reverse=True):
                        if path.is_dir():
                            try:
                                path.rmdir()
                            except OSError:
                                pass
                    try:
                        run_dir.rmdir()
                        deleted_empty_runs += 1
                    except OSError:
                        pass
            except OSError:
                pass

    cache_dir = work / "cache_inputs"
    if cache_dir.is_dir() and cache_ttl > 0:
        for path in [*cache_dir.glob("*.json"), *cache_dir.glob("*.series.f64.bin")]:
            try:
                if now_ts - path.stat().st_mtime > cache_ttl:
                    path.unlink(missing_ok=True)
                    deleted_cache += 1
            except OSError:
                pass

    if deleted_replay or deleted_cache or deleted_empty_runs:
        logging.getLogger(__name__).info(
            "work ephemera cleanup: deleted_replay=%s deleted_cache=%s deleted_empty_runs=%s",
            deleted_replay,
            deleted_cache,
            deleted_empty_runs,
        )
    return {
        "deleted_replay": deleted_replay,
        "deleted_cache": deleted_cache,
        "deleted_empty_runs": deleted_empty_runs,
    }


def cleanup_run_workdir(run_id: str, *, keep_artifacts: bool = True) -> None:
    """
    当該 run の一時ファイルだけを削除する（他 run には触れない）。
    keep_artifacts=True のとき artifacts.* ディレクトリは残す。
    """
    try:
        rid = (run_id or "").strip()
        if not rid or "/" in rid or "\\" in rid or ".." in rid:
            return
        base = _base_dir()
        run_dir = (base / "work" / "runs" / rid).resolve()
        work_runs = (base / "work" / "runs").resolve()
        if work_runs not in run_dir.parents and run_dir != work_runs:
            return
        if not run_dir.exists():
            return

        if not keep_artifacts:
            shutil.rmtree(run_dir, ignore_errors=True)
            return

        from app.settings import get_settings

        if get_settings().keep_run_files:
            return
        for pattern in ("input.*", "output.*", "builder.log.tmp", "input.cache.tmp.*"):
            for p in run_dir.glob(pattern):
                try:
                    if p.is_file():
                        p.unlink(missing_ok=True)
                except Exception:
                    pass
    except Exception:
        pass


def artifact_dir_from_output(work_dir: Path, output_data: dict[str, Any]) -> Path | None:
    """
    C++ ソルバが返す output.json の `artifact_dir` から、work_dir 配下の artifact パスを解決する。
    work_dir 直下に無ければ work/runs/*/ も検索する。

    注意: 未作成パスを返さない（mkdir で空シェルを作ってしまうのを防ぐ）。
    """
    artifact_dir = output_data.get("artifact_dir")
    if not isinstance(artifact_dir, str) or not artifact_dir:
        return None

    artifact_dir_path = (work_dir / artifact_dir).resolve()
    work_root = work_dir.resolve()
    if artifact_dir_path.is_dir() and (
        work_root in artifact_dir_path.parents or artifact_dir_path == work_root
    ):
        return artifact_dir_path

    return resolve_artifact_path(artifact_dir)


def attach_log_tail_to_output(
    output_data: dict[str, Any],
    *,
    max_chars: int = 4000,
) -> str | None:
    """
    失敗時に solver.log 末尾を result.log.text へ埋め込み、リモートでも即読めるようにする。
    """
    if not isinstance(output_data, dict):
        return None

    artifact_dir_name = output_data.get("artifact_dir")
    if isinstance(artifact_dir_name, str) and artifact_dir_name:
        artifact_dir_path = resolve_artifact_path(artifact_dir_name)
    else:
        artifact_dir_path = None
    if artifact_dir_path is None:
        work_dir = _base_dir() / "work"
        artifact_dir_path = artifact_dir_from_output(work_dir, output_data)
    if artifact_dir_path is None:
        return None

    log_file = output_data.get("log_file")
    if not isinstance(log_file, str) or not log_file:
        log_file = "solver.log"
    log_path = artifact_dir_path / log_file
    if not log_path.is_file():
        return None

    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return None

    if max_chars > 0 and len(text) > max_chars:
        text = text[-max_chars:]

    log_obj = output_data.get("log")
    if not isinstance(log_obj, dict):
        log_obj = {}
        output_data["log"] = log_obj
    log_obj["text"] = text
    return text


def write_artifact_manifest(output_data: dict[str, Any]) -> Path | None:
    """
    artifact_dir 配下に manifest.json を保存する。
    - artifact取得APIのホワイトリスト/メタ情報として使う
    - work/output.json は上書きされ得るので、artifact側に固定で残す
    """
    artifact_dir_name = output_data.get("artifact_dir")
    if isinstance(artifact_dir_name, str) and artifact_dir_name:
        artifact_dir_path = artifact_dir_for_manifest_write(artifact_dir_name)
    else:
        artifact_dir_path = None
    if artifact_dir_path is None:
        work_dir = _base_dir() / "work"
        artifact_dir_path = artifact_dir_from_output(work_dir, output_data)
    if artifact_dir_path is None:
        return None
    artifact_dir_path.mkdir(parents=True, exist_ok=True)

    manifest_path = artifact_dir_path / "manifest.json"
    result_files = output_data.get("result_files")
    if not isinstance(result_files, dict):
        result_files = {}

    compat_files = dict(result_files)
    if isinstance(output_data.get("log_file"), str) and output_data.get("log_file"):
        compat_files["log"] = output_data["log_file"]
    if isinstance(output_data.get("builder_log_file"), str) and output_data.get("builder_log_file"):
        compat_files["builder_log"] = output_data["builder_log_file"]
    compat_files["manifest"] = "manifest.json"

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "output": output_data,
        "result_files": result_files,
        "files": compat_files,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path


def attach_builder_log_to_artifacts(
    output_data: dict[str, Any],
    *,
    builder_log_path: Path,
    artifact_filename: str = "builder.log",
    delete_source: bool = False,
    build_stats: tuple[int, int, int] | None = None,
    build_config: dict[str, Any] | None = None,
) -> Path | None:
    """
    builder のログファイルを artifacts 配下にコピーし、output_data に参照キーを追加する。
    """
    if not builder_log_path or not isinstance(builder_log_path, Path):
        return None
    if not builder_log_path.exists() or not builder_log_path.is_file():
        return None

    if build_stats is None and build_config is not None:
        try:
            build_stats = (
                len(build_config.get("nodes") or []),
                len(build_config.get("thermal_branches") or []),
                len(build_config.get("ventilation_branches") or []),
            )
        except Exception:
            pass

    if build_stats is not None:
        try:
            n_nodes, n_thermal, n_vent = build_stats
            msg = "ビルド結果: ノード=%d, 熱ブランチ=%d, 換気ブランチ=%d" % (n_nodes, n_thermal, n_vent)
            with open(builder_log_path, "a", encoding="utf-8") as f:
                f.write(
                    "%s [INFO] %s\n"
                    % (datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S,%f")[:-3], msg)
                )
        except (ValueError, OSError):
            pass

    artifact_dir_name = output_data.get("artifact_dir")
    artifact_dir_path = None
    if isinstance(artifact_dir_name, str) and artifact_dir_name:
        artifact_dir_path = resolve_artifact_path(artifact_dir_name)
    if artifact_dir_path is None:
        artifact_dir_path = artifact_dir_from_output(_base_dir() / "work", output_data)
    if artifact_dir_path is None or not artifact_dir_path.is_dir():
        return None

    dest = artifact_dir_path / artifact_filename
    try:
        shutil.copy2(builder_log_path, dest)
    except Exception:
        return None
    finally:
        if delete_source:
            try:
                builder_log_path.unlink()
            except Exception:
                pass

    output_data["builder_log_file"] = artifact_filename
    return dest
