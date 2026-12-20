"""BuildOptions 解決の回帰テスト。"""
from __future__ import annotations

import pytest

from app.builder.build_options import BuildOptions


def test_build_options_defaults():
    opt = BuildOptions.resolve({})
    assert opt.add_surface is True
    assert opt.add_aircon is True
    assert opt.add_capacity is True
    assert opt.add_moisture_capacity is True
    assert opt.add_surface_solar is True
    assert opt.add_surface_nocturnal is True
    assert opt.add_surface_radiation is True
    assert opt.add_surface_radiation_exclude_glass is False
    assert opt.surface_layer_method == "rc"


def test_build_options_prefers_function_args():
    opt = BuildOptions.resolve(
        {"builder": {"add_surface": True}, "add_aircon": True},
        add_surface=False,
        add_aircon=False,
    )
    assert opt.add_surface is False
    assert opt.add_aircon is False


def test_build_options_reads_builder_then_toplevel():
    opt = BuildOptions.resolve(
        {
            "builder": {"add_surface": False, "add_surface_radiation_exclude_glass": True},
            "add_aircon": False,
        }
    )
    assert opt.add_surface is False
    assert opt.add_aircon is False
    assert opt.add_surface_radiation_exclude_glass is True


@pytest.mark.parametrize("key,value", [
    ("surface_layer_method", "response"), ("response_method", "arx_rc"), ("response_terms", 4),
])
def test_removed_wall_options(key, value):
    for raw in ({key: value}, {"builder": {key: value}}):
        with pytest.raises(ValueError, match="rc"):
            BuildOptions.resolve(raw, surface_layer_method="rc")
    with pytest.raises(ValueError, match="rc"):
        BuildOptions.resolve({}, **{key: value})
