"""配布している例と教材が、書いてあるとおりに使えることを確かめる（計算サーバーは使わない）。"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import runpy
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
TUTORIALS = ROOT / "tutorials"
NOTEBOOKS = sorted(TUTORIALS.glob("*.ipynb"))


@pytest.fixture(scope="module")
def weather_file(tmp_path_factory) -> Path:
    """合成気象を HASP 形式（1日7行、3桁×24時間）で書く。"""
    hour = np.arange(8760) % 24
    sun = np.maximum(0.0, np.sin(np.pi * (hour - 6) / 12))
    columns = [
        600 - 40 * np.cos(2 * np.pi * (hour - 3) / 24),  # 外気温 10±4 ℃
        np.full(8760, 50),  # 絶対湿度 5 g/kg'
        400 * sun,
        100 * sun,
        np.full(8760, 40),
        np.full(8760, 8),
        np.full(8760, 20),
    ]
    lines = []
    for day in range(365):
        part = slice(day * 24, day * 24 + 24)
        lines += ["".join(f"{int(round(v)):3d}" for v in column[part]) for column in columns]
    path = tmp_path_factory.mktemp("weather") / "synthetic.has"
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return path


def test_standard_house_ac4_example_builds_from_hasp(weather_file):
    example = runpy.run_path(str(ROOT / "examples" / "vs_simheat_sample.py"))
    config = example["build_input_data"](weather_file)

    index = config["simulation"]["index"]
    assert (index["timestep"], index["length"]) == (3600, 8760)
    assert {a["set"] for a in config["aircon"]} == {"LD", "寝室", "子供室1", "子供室2"}
    nodes = {n["key"]: n for n in config["nodes"]}
    assert nodes["外部"]["x"].iloc[0] == pytest.approx(0.005)
    for surface in config["surfaces"]:
        left, right = surface["key"].split("||")[0].split("->")
        assert left in nodes and right in nodes


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.stem[:2] + p.stem[-6:])
def test_notebook_code_parses_and_pins_one_release(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = "\n".join(
        line
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
        for line in "".join(cell["source"]).splitlines()
        if not line.startswith("%")
    )
    ast.parse(code)

    pinned = (TUTORIALS / "requirements.txt").read_text(encoding="utf-8")
    release = re.search(r"vtsimnx@(v[\d.]+)", pinned)
    assert release is not None
    text = "".join("".join(cell["source"]) for cell in notebook["cells"])
    assert set(re.findall(r"vtsimnx(?:\.git)?@(v[\d.]+\d)", text)) <= {release[1]}


def test_tutorial_manifest_matches_files():
    manifest = json.loads((TUTORIALS / "input_manifest.json").read_text(encoding="utf-8"))
    hashes = {t["file"]: t["notebook_sha256"] for t in manifest["tutorials"]} | manifest["assets_sha256"]
    assert len(manifest["tutorials"]) == 18
    for name, expected in hashes.items():
        assert hashlib.sha256((TUTORIALS / name).read_bytes()).hexdigest() == expected, name
