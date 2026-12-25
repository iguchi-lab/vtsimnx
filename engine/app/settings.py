"""VTSIMNX_* 環境変数の一元定義（Issue #165 / L1）。

起動時・利用時は `get_settings()` / `Settings.from_environ()` 経由で読む。
名前・既定値・説明は `ENV_CATALOG` に集約し、`python -m app.settings` で表を出せる。
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any, Mapping


def _env_int(name: str, default: int, environ: Mapping[str, str] | None = None) -> int:
    env = os.environ if environ is None else environ
    raw = env.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        return int(str(raw).strip())
    except ValueError:
        return default


def _env_flag(name: str, environ: Mapping[str, str] | None = None) -> bool:
    """値が設定されていれば真（空文字も「設定あり」扱い）。"""
    env = os.environ if environ is None else environ
    return name in env


def _env_str(name: str, default: str = "", environ: Mapping[str, str] | None = None) -> str:
    env = os.environ if environ is None else environ
    return str(env.get(name, default))


INPUT_SERIES_MODES = ("json", "binary")


def _input_series_mode(raw: str) -> str:
    # 不正値は他の数値設定と同じく既定へ戻す
    mode = raw.strip().lower()
    return mode if mode in INPUT_SERIES_MODES else "binary"


# 文書化用カタログ（コードが参照する既定値の正本）
ENV_CATALOG: list[dict[str, str]] = [
    {"name": "VTSIMNX_MAX_WORKERS", "default": "1", "kind": "int", "summary": "ジョブ ThreadPool 上限"},
    {"name": "VTSIMNX_JOB_TTL_SEC", "default": "86400", "kind": "int", "summary": "完了ジョブ保持 TTL（0 で無効）"},
    {"name": "VTSIMNX_MAX_JOB_RECORDS", "default": "1000", "kind": "int", "summary": "ジョブレコード上限（0 で無効）"},
    {"name": "VTSIMNX_ARTIFACT_TTL_SEC", "default": "604800", "kind": "int", "summary": "成果物 TTL（0 で無効）"},
    {
        "name": "VTSIMNX_ARTIFACT_MAX_BYTES_PER_RUN",
        "default": str(2 * 1024**3),
        "kind": "int",
        "summary": "run あたり成果物上限バイト（0 で無効）",
    },
    {
        "name": "VTSIMNX_ARTIFACT_MAX_TOTAL_BYTES",
        "default": str(50 * 1024**3),
        "kind": "int",
        "summary": "work 全体成果物上限バイト（0 で無効）",
    },
    {
        "name": "VTSIMNX_ARTIFACT_CLEANUP_MIN_INTERVAL_SEC",
        "default": "300",
        "kind": "int",
        "summary": "稼働中 artifact cleanup の最短間隔",
    },
    {"name": "VTSIMNX_ARTIFACT_STORE", "default": "local", "kind": "str", "summary": "成果物ストア（local）"},
    {"name": "VTSIMNX_REPLAY_TTL_SEC", "default": "604800", "kind": "int", "summary": "失敗 replay TTL（0 で無効）"},
    {
        "name": "VTSIMNX_INPUT_CACHE_TTL_SEC",
        "default": "604800",
        "kind": "int",
        "summary": "入力キャッシュ TTL（0 で無効）",
    },
    {"name": "VTSIMNX_KEEP_RUN_FILES", "default": "(unset)", "kind": "flag", "summary": "run 入出力を残す"},
    {"name": "VTSIMNX_PRETTY_INPUT", "default": "(unset)", "kind": "flag", "summary": "入力 JSON を pretty 書き出し"},
    {"name": "VTSIMNX_INPUT_CACHE", "default": "(unset)", "kind": "flag", "summary": "入力 JSON キャッシュを使う"},
    {
        "name": "VTSIMNX_INPUT_SERIES",
        "default": "binary",
        "kind": "str",
        "summary": "ソルバへの入力時系列の渡し方（binary: float64 別ファイル / json: 全て JSON、Issue #203）",
    },
    {
        "name": "VTSIMNX_SOLVER_TIMEOUT",
        "default": "(unset)",
        "kind": "int?",
        "summary": "ソルバ subprocess タイムアウト秒（未設定/0 で無制限）",
    },
    {"name": "VTSIMNX_API_KEY", "default": "", "kind": "str", "summary": "単一 API キー（後方互換）"},
    {"name": "VTSIMNX_API_KEYS", "default": "", "kind": "str", "summary": "複数 API キー（カンマ/改行）"},
    {"name": "VTSIMNX_API_KEYS_JSON", "default": "", "kind": "str", "summary": "API キー JSON 配列"},
    {"name": "VTSIMNX_RATE_LIMIT_PER_MIN", "default": "120", "kind": "int", "summary": "API 分間レート上限（0 で無効）"},
    {
        "name": "VTSIMNX_MAX_JSON_BODY_BYTES",
        "default": str(256 * 1024 * 1024),
        "kind": "int",
        "summary": "JSON ボディ上限（展開後含む、0 以下で無効）",
    },
    {
        "name": "VTSIMNX_MAX_GZIP_BODY_BYTES",
        "default": str(64 * 1024 * 1024),
        "kind": "int",
        "summary": "gzip 転送サイズ上限（0 以下で無効）",
    },
    {"name": "VTSIMNX_BUILDER_LOG_FILE", "default": "(unset)", "kind": "str?", "summary": "builder ログの固定ファイル"},
    {"name": "VTSIMNX_BUILDER_LOG_DIR", "default": "(unset)", "kind": "str?", "summary": "builder ログ出力ディレクトリ"},
]


@dataclass(frozen=True)
class Settings:
    max_workers: int = 1
    job_ttl_sec: int = 24 * 3600
    max_job_records: int = 1000
    artifact_ttl_sec: int = 7 * 24 * 3600
    artifact_max_bytes_per_run: int = 2 * 1024**3
    artifact_max_total_bytes: int = 50 * 1024**3
    artifact_cleanup_min_interval_sec: int = 300
    artifact_store: str = "local"
    replay_ttl_sec: int = 7 * 24 * 3600
    input_cache_ttl_sec: int = 7 * 24 * 3600
    keep_run_files: bool = False
    pretty_input: bool = False
    input_cache: bool = False
    input_series: str = "binary"
    solver_timeout_sec: int | None = None
    api_key: str = ""
    api_keys: str = ""
    api_keys_json: str = ""
    rate_limit_per_min: int = 120
    max_json_body_bytes: int = 256 * 1024 * 1024
    max_gzip_body_bytes: int = 64 * 1024 * 1024
    builder_log_file: str | None = None
    builder_log_dir: str | None = None

    @classmethod
    def from_environ(cls, environ: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if environ is None else environ
        timeout_raw = _env_str("VTSIMNX_SOLVER_TIMEOUT", "", env).strip()
        timeout: int | None = None
        if timeout_raw:
            try:
                t = int(timeout_raw)
                if t > 0:
                    timeout = t
            except ValueError:
                timeout = None

        builder_file = env.get("VTSIMNX_BUILDER_LOG_FILE")
        builder_dir = env.get("VTSIMNX_BUILDER_LOG_DIR")
        keep = _env_flag("VTSIMNX_KEEP_RUN_FILES", env)
        pretty = _env_flag("VTSIMNX_PRETTY_INPUT", env)
        if keep and not _env_flag("VTSIMNX_PRETTY_INPUT", env):
            pretty = True

        return cls(
            max_workers=max(1, _env_int("VTSIMNX_MAX_WORKERS", 1, env)),
            job_ttl_sec=_env_int("VTSIMNX_JOB_TTL_SEC", 24 * 3600, env),
            max_job_records=_env_int("VTSIMNX_MAX_JOB_RECORDS", 1000, env),
            artifact_ttl_sec=_env_int("VTSIMNX_ARTIFACT_TTL_SEC", 7 * 24 * 3600, env),
            artifact_max_bytes_per_run=_env_int(
                "VTSIMNX_ARTIFACT_MAX_BYTES_PER_RUN", 2 * 1024**3, env
            ),
            artifact_max_total_bytes=_env_int(
                "VTSIMNX_ARTIFACT_MAX_TOTAL_BYTES", 50 * 1024**3, env
            ),
            artifact_cleanup_min_interval_sec=_env_int(
                "VTSIMNX_ARTIFACT_CLEANUP_MIN_INTERVAL_SEC", 300, env
            ),
            artifact_store=(_env_str("VTSIMNX_ARTIFACT_STORE", "local", env).strip().lower() or "local"),
            replay_ttl_sec=_env_int("VTSIMNX_REPLAY_TTL_SEC", 7 * 24 * 3600, env),
            input_cache_ttl_sec=_env_int("VTSIMNX_INPUT_CACHE_TTL_SEC", 7 * 24 * 3600, env),
            keep_run_files=keep,
            pretty_input=pretty,
            input_cache=_env_flag("VTSIMNX_INPUT_CACHE", env),
            input_series=_input_series_mode(_env_str("VTSIMNX_INPUT_SERIES", "binary", env)),
            solver_timeout_sec=timeout,
            api_key=_env_str("VTSIMNX_API_KEY", "", env).strip(),
            api_keys=_env_str("VTSIMNX_API_KEYS", "", env).strip(),
            api_keys_json=_env_str("VTSIMNX_API_KEYS_JSON", "", env).strip(),
            rate_limit_per_min=_env_int("VTSIMNX_RATE_LIMIT_PER_MIN", 120, env),
            max_json_body_bytes=_env_int("VTSIMNX_MAX_JSON_BODY_BYTES", 256 * 1024 * 1024, env),
            max_gzip_body_bytes=_env_int("VTSIMNX_MAX_GZIP_BODY_BYTES", 64 * 1024 * 1024, env),
            builder_log_file=builder_file,
            builder_log_dir=builder_dir,
        )

    @property
    def api_auth_configured(self) -> bool:
        return bool(self.api_key or self.api_keys or self.api_keys_json)

    def to_public_dict(self) -> dict[str, Any]:
        """秘密を除いた設定スナップショット（診断用）。"""
        data = asdict(self)
        for secret in ("api_key", "api_keys", "api_keys_json"):
            if data.get(secret):
                data[secret] = "***"
        return data


def get_settings() -> Settings:
    """現在の環境変数から Settings を構築する。

    モジュール横断の getenv 直読みをやめ、既定値と名前をここに集約する。
    テストの monkeypatch と両立するため、呼び出しごとに読み直す。
    プロセス起動時に一度だけ固定したい場合は `Settings.from_environ()` の結果を保持する。
    """
    return Settings.from_environ()


def render_env_catalog_markdown() -> str:
    lines = [
        "# VTSIMNX 環境変数一覧",
        "",
        "`engine/app/settings.py` の `ENV_CATALOG` から生成。",
        "",
        "C++ソルバの計算・診断用環境変数は [ソルバ環境変数一覧](solver_env_vars.md) を参照。",
        "",
        "| 変数 | 既定 | 種別 | 説明 |",
        "|---|---|---|---|",
    ]
    for row in ENV_CATALOG:
        lines.append(
            f"| `{row['name']}` | {row['default']} | {row['kind']} | {row['summary']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="VTSimNX settings / env catalog")
    parser.add_argument(
        "--write-docs",
        type=str,
        default="",
        help="Write markdown catalog to this path (e.g. engine/docs/env_vars.md)",
    )
    parser.add_argument("--show-values", action="store_true", help="Print current Settings (secrets redacted)")
    args = parser.parse_args()
    if args.write_docs:
        path = args.write_docs
        with open(path, "w", encoding="utf-8") as f:
            f.write(render_env_catalog_markdown())
        print(f"wrote {path}")
    else:
        print(render_env_catalog_markdown())
    if args.show_values:
        import json

        print(json.dumps(get_settings().to_public_dict(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
