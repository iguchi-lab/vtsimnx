"""Unit tests for centralized VTSIMNX_* settings."""

from __future__ import annotations

from app.settings import ENV_CATALOG, Settings, get_settings, render_env_catalog_markdown


def test_defaults_from_empty_environ():
    s = Settings.from_environ({})
    assert s.max_workers == 1
    assert s.job_ttl_sec == 86400
    assert s.keep_run_files is False
    assert s.pretty_input is False
    assert s.solver_timeout_sec is None
    assert s.api_auth_configured is False


def test_keep_run_files_implies_pretty_input_unless_explicit():
    s = Settings.from_environ({"VTSIMNX_KEEP_RUN_FILES": "1"})
    assert s.keep_run_files is True
    assert s.pretty_input is True
    s2 = Settings.from_environ({"VTSIMNX_KEEP_RUN_FILES": "1", "VTSIMNX_PRETTY_INPUT": ""})
    # flag is presence-based; empty value still counts as set
    assert s2.pretty_input is True


def test_solver_timeout_and_workers(monkeypatch):
    monkeypatch.setenv("VTSIMNX_SOLVER_TIMEOUT", "30")
    monkeypatch.setenv("VTSIMNX_MAX_WORKERS", "3")
    s = get_settings()
    assert s.solver_timeout_sec == 30
    assert s.max_workers == 3


def test_env_catalog_covers_settings_fields():
    names = {row["name"] for row in ENV_CATALOG}
    assert "VTSIMNX_MAX_WORKERS" in names
    assert "VTSIMNX_ARTIFACT_TTL_SEC" in names
    md = render_env_catalog_markdown()
    assert "VTSIMNX_API_KEY" in md
