"""raw_config の項目一覧を Pydantic スキーマ（RawSimConfig）から生成する。

使い方:
    python scripts/gen_raw_config_reference.py          # engine/docs/raw_config_fields.md を書く
    python scripts/gen_raw_config_reference.py --check  # 生成結果と差があれば終了コード1

説明文の正本は engine/app/schemas/config.py の Field(description=...) です。
表を直すときは生成物ではなくスキーマを直してください。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "engine" / "docs" / "raw_config_fields.md"

sys.path.insert(0, str(ROOT / "engine"))

from app.schemas.config import RawSimConfig  # noqa: E402

# 見出しに使う日本語名。未登録のモデルはクラス名のまま出す。
TITLES = {
    "RawSimConfig": "トップレベル",
    "SimulationSection": "simulation",
    "SimulationIndex": "simulation.index",
    "SimulationTolerance": "simulation.tolerance",
    "SimulationCalcFlag": "simulation.calc_flag",
    "SimulationLog": "simulation.log",
    "SimulationIteration": "simulation.iteration",
    "SimulationCoupling": "simulation.coupling",
    "SimulationWarmup": "simulation.warmup",
    "NodeModel": "nodes[]",
    "VentilationBranchModel": "ventilation_branches[]",
    "ThermalBranchModel": "thermal_branches[]",
    "BuilderOptions": "builder",
    "SurfaceModel": "surfaces[]",
    "SurfaceLayerModel": "surfaces[].layers[]",
    "AirconModel": "aircon[]",
    "AcSpecModel": "ac_spec",
    "ModeCapacityModel": "ac_spec.Q / P / P_fan / V_inner / V_outer",
    "CapacityRatingModel": "ac_spec.<量>.cooling / heating",
    "MinProcessModel": "ac_spec.min_process",
    "HeatRecoveryVentModel": "heat_recovery_vent[]",
    "HeatRecoveryFanModel": "heat_recovery_vent[].supply / exhaust",
    "HeatSourceModel": "heat_source[]",
    "HumiditySourceModel": "humidity_source[]",
}

# トップレベルの互換 builder オプションは builder セクションと同じなので一行にまとめる。
TOP_LEVEL_BUILDER_COMPAT = {
    "surface_layer_method", "response_method", "response_terms", "add_surface", "add_aircon",
    "add_heat_recovery_vent", "add_capacity", "add_moisture_capacity", "add_surface_solar",
    "add_surface_nocturnal", "add_surface_radiation", "add_surface_radiation_exclude_glass",
}


# ScalarOrSeries（config.py）の JSON スキーマ。数値・真偽・文字列の定数または配列。
SCALAR_OR_SERIES = {
    json.dumps(p, sort_keys=True)
    for p in (
        {"type": "number"}, {"type": "integer"}, {"type": "boolean"},
        {"type": "array", "items": {"type": "number"}},
        {"type": "array", "items": {"type": "integer"}},
        {"type": "array", "items": {"type": "boolean"}},
        {"type": "string"}, {"type": "array", "items": {"type": "string"}},
    )
}


def ref_name(ref: str) -> str:
    return ref.rsplit("/", 1)[-1]


def type_text(prop: dict[str, Any]) -> str:
    if "$ref" in prop:
        name = ref_name(prop["$ref"])
        return f"[{TITLES.get(name, name)}](#{anchor(name)})"
    if "allOf" in prop and len(prop["allOf"]) == 1:
        return type_text(prop["allOf"][0])
    if "anyOf" in prop:
        kinds = {json.dumps(p, sort_keys=True) for p in prop["anyOf"] if p.get("type") != "null"}
        if kinds == SCALAR_OR_SERIES:
            return "時系列可"
        parts = [type_text(p) for p in prop["anyOf"] if p.get("type") != "null"]
        seen: list[str] = []
        for p in parts:
            if p not in seen:
                seen.append(p)
        return " | ".join(seen)
    if "enum" in prop:
        return " / ".join(f"`{json.dumps(v, ensure_ascii=False)}`" for v in prop["enum"])
    if "const" in prop:
        return f"`{json.dumps(prop['const'], ensure_ascii=False)}`"
    t = prop.get("type")
    if t == "array":
        return type_text(prop.get("items", {})) + "[]"
    if t == "object":
        return "object"
    return {"string": "string", "number": "number", "integer": "integer", "boolean": "bool"}.get(t, t or "any")


def constraint_text(prop: dict[str, Any]) -> str:
    out = []
    for p in [prop] + [p for p in prop.get("anyOf", []) if p.get("type") != "null"]:
        for key, sym in (("minimum", "≥"), ("exclusiveMinimum", ">"), ("maximum", "≤"), ("exclusiveMaximum", "<")):
            if key in p:
                out.append(f"{sym} {p[key]}")
    return ", ".join(dict.fromkeys(out))


def anchor(model: str) -> str:
    return model.lower()


def cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def render() -> str:
    schema = RawSimConfig.model_json_schema(by_alias=True)
    defs = schema.get("$defs", {})
    defs["RawSimConfig"] = {k: v for k, v in schema.items() if k != "$defs"}

    order: list[str] = []
    queue = ["RawSimConfig"]
    while queue:
        name = queue.pop(0)
        if name in order:
            continue
        order.append(name)
        for prop in defs[name].get("properties", {}).values():
            for ref in json.dumps(prop).split('"$ref": "')[1:]:
                child = ref_name(ref.split('"', 1)[0])
                if child not in order and child not in queue:
                    queue.append(child)

    lines = [
        "# raw_config 項目一覧（自動生成）",
        "",
        "> **自動生成** — `python scripts/gen_raw_config_reference.py` が "
        "`engine/app/schemas/config.py` の Pydantic スキーマから作ります。この表を手で直さず、"
        "スキーマの `Field(description=...)` を直して再生成してください。CI は差分があると失敗します。",
        "",
        "項目の意味と組み立て順は [入力JSONの組み立て](../../docs/ai_input_guide.md)、builder の展開規則は "
        "[builder_json.md](builder_json.md) です。既定は空欄なら「未指定」（builder・solver 側の既定は説明欄）。"
        "時系列可の項目は、定数か長さ `simulation.index.length`（または1）の配列です。",
        "",
        "未知キーは `/validate` の `unknown_keys=error` で拒否されます。",
        "",
    ]
    for name in order:
        d = defs[name]
        title = TITLES.get(name, name)
        lines.append(f'<a id="{anchor(name)}"></a>')
        lines.append("")
        lines.append(f"## {title}")
        lines.append("")
        if d.get("description") and name != "RawSimConfig":
            lines.append(cell(d["description"].strip()))
            lines.append("")
        lines.append("| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |")
        lines.append("|---|---|---|---|---|---|---|")
        required = set(d.get("required", []))
        compat = []
        for key, prop in d.get("properties", {}).items():
            if name == "RawSimConfig" and key in TOP_LEVEL_BUILDER_COMPAT:
                compat.append(key)
                continue
            default = prop.get("default")
            default_text = "" if default is None else f"`{json.dumps(default, ensure_ascii=False)}`"
            unit = prop.get("unit", "")
            lines.append(
                "| `{}` | {} | {} | {} | {} | {} | {} |".format(
                    key,
                    cell(type_text(prop)),
                    "✓" if key in required else "",
                    cell(default_text),
                    cell(constraint_text(prop)),
                    cell(unit),
                    cell(prop.get("description", "")),
                )
            )
        lines.append("")
        if compat:
            lines.append(
                "互換のため、[builder](#builderoptions) の各キー（"
                + ", ".join(f"`{k}`" for k in compat)
                + "）はトップレベルにも書けます。"
            )
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="生成結果と差があれば失敗する")
    args = ap.parse_args()
    text = render()
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current != text:
            print(f"{OUT.relative_to(ROOT)} が古いです。python scripts/gen_raw_config_reference.py を実行してください。")
            return 1
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
