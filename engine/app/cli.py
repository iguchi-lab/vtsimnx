"""CLI 単発実行（API /run と同経路）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError as SchemaValidationError

from app.builder.validate import ConfigFileError, ValidationError
from app.schemas.config import UnknownFieldError
from app.services.simulation import run_simulation_core


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run VTSimNX once (same path as API /run)")
    parser.add_argument("input_path", type=str, help="Input JSON file path (raw config)")
    parser.add_argument("--output", type=str, default=None, help="Write JSON to this path")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--validate-only", action="store_true", help="Validate raw config without running the solver")
    action.add_argument("--build-only", action="store_true", help="Build expanded solver config without running the solver")
    parser.add_argument("--unknown-keys", choices=("strip", "error"), default="strip", help="Unknown raw field policy")
    g = parser.add_mutually_exclusive_group()
    g.add_argument("--debug", action="store_true", help="デバッグ: verbosity を引き上げる（最低 debug_verbosity）")
    g.add_argument("--quiet", action="store_true", help="静かに: verbosity=0（silent）にする")
    parser.add_argument("--debug-verbosity", type=int, default=2, help="--debug時のverbosity下限（既定: 2）")
    parser.add_argument("--verbosity", type=int, default=None, help="verbosityを明示指定（指定時は--debug/--quietより優先）")
    args = parser.parse_args(argv)

    try:
        raw = json.loads(Path(args.input_path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValidationError("input.json root must be object")
        if args.verbosity is not None:
            sim = raw.get("simulation")
            if not isinstance(sim, dict):
                sim = {}
                raw["simulation"] = sim
            log = sim.get("log")
            if not isinstance(log, dict):
                log = {}
                sim["log"] = log
            log["verbosity"] = int(args.verbosity)
            debug = True
            debug_verbosity = int(args.verbosity)
        elif args.quiet:
            sim = raw.get("simulation")
            if not isinstance(sim, dict):
                sim = {}
                raw["simulation"] = sim
            log = sim.get("log")
            if not isinstance(log, dict):
                log = {}
                sim["log"] = log
            log["verbosity"] = 0
            debug = True
            debug_verbosity = 0
        else:
            debug = bool(args.debug)
            debug_verbosity = int(args.debug_verbosity)

        if args.validate_only or args.build_only:
            from app.schemas.request import SimulationRequest
            from app.services.inspect import build_config_only, inspect_config

            req = SimulationRequest.model_validate({"config": raw, "unknown_keys": args.unknown_keys})
            if args.build_only:
                payload = build_config_only(req)
            else:
                checked = inspect_config(req)
                payload = {"ok": checked["ok"], "issues": checked["issues"]}
            exit_code = 0 if payload["ok"] else 2
        else:
            resp = run_simulation_core(raw_config=raw, debug=debug, debug_verbosity=debug_verbosity,
                                       unknown_keys=args.unknown_keys)
            payload = resp.model_dump()
            result = payload["result"]
            exit_code = 0 if result.get("status") == "ok" and not result.get("error") else 1
        for warning in payload.get("warnings") or []:
            text_w = str(warning).strip()
            if text_w:
                sys.stderr.write(f"warning: {text_w}\n")
        text = json.dumps(payload, ensure_ascii=False, indent=2)

        if args.output:
            Path(args.output).write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text + "\n")
        return exit_code
    except (ValidationError, ConfigFileError, SchemaValidationError, UnknownFieldError, json.JSONDecodeError) as e:
        sys.stderr.write(str(e) + "\n")
        return 2
    except Exception as e:
        sys.stderr.write(str(e) + "\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
