"""型付き config スキーマと unknown_keys モードのテスト。"""
import pytest

httpx = pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402
from app.schemas import RawSimConfig, prepare_raw_config, UnknownFieldError  # noqa: E402


MIN_CFG = {
    "simulation": {
        "index": {
            "start": "2025-01-01T00:00:00Z",
            "end": "2025-01-01T01:00:00Z",
            "timestep": 60,
            "length": 60,
        }
    },
    "nodes": [{"key": "N1"}],
    "ventilation_branches": [],
    "thermal_branches": [],
}


def test_openapi_exposes_simulation_index():
    schema = app.openapi()
    components = schema["components"]["schemas"]
    assert "SimulationRequest" in components
    assert "RawSimConfig" in components
    assert "SimulationIndex" in components
    assert "SimulationSection" in components
    idx = components["SimulationIndex"]["properties"]
    for key in ("start", "end", "timestep", "length"):
        assert key in idx
    raw = components["RawSimConfig"]["properties"]
    for key in (
        "simulation",
        "nodes",
        "ventilation_branches",
        "thermal_branches",
        "surfaces",
        "aircon",
        "builder",
        "heat_source",
        "humidity_source",
    ):
        assert key in raw
    for name in ("AcSpecModel", "HeatSourceModel", "HumiditySourceModel"):
        assert name in components
    hs = components["HeatSourceModel"]["properties"]
    assert "room" in hs
    assert "generation_rate" in hs
    ac = components["AcSpecModel"]["properties"]
    for key in ("Q", "P", "V_inner", "min_process"):
        assert key in ac
    assert "unknown_keys" in components["SimulationRequest"]["properties"]
    paths = schema["paths"]
    assert "/validate" in paths
    assert "/build" in paths


def test_prepare_raw_config_strip_unknown_node_field():
    cfg = {
        **MIN_CFG,
        "nodes": [{"key": "N1", "typo_field": 1}],
    }
    data, warnings, details = prepare_raw_config(cfg, unknown_keys="strip")
    assert "typo_field" not in data["nodes"][0]
    assert any("typo_field" in w for w in warnings)
    assert details[0]["code"] == "unknown_field_stripped"


def test_prepare_raw_config_error_on_unknown():
    cfg = {
        **MIN_CFG,
        "nodes": [{"key": "N1", "typo_field": 1}],
    }
    with pytest.raises(UnknownFieldError):
        prepare_raw_config(cfg, unknown_keys="error")


def test_run_strip_unknown_returns_warning():
    import app.services.simulation as sim_svc

    sim_svc.run_solver = lambda _cfg, **_kw: {"status": "ok", "artifact_dir": "artifacts.x", "result_files": {}}
    with TestClient(app) as client:
        payload = {
            "config": {
                **MIN_CFG,
                "nodes": [{"key": "N1", "unknown_field": 99}],
            },
            "unknown_keys": "strip",
        }
        resp = client.post("/run", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert any(d.get("code") == "unknown_field_stripped" for d in body.get("warning_details", []))


def test_run_error_unknown_returns_422():
    import app.services.simulation as sim_svc

    sim_svc.run_solver = lambda _cfg, **_kw: {"status": "ok"}
    with TestClient(app) as client:
        payload = {
            "config": {
                **MIN_CFG,
                "nodes": [{"key": "N1", "unknown_field": 99}],
            },
            "unknown_keys": "error",
        }
        resp = client.post("/run", json=payload)
        assert resp.status_code == 422
        err = resp.json()["error"]
        assert err["code"] in ("unknown_field", "validation_error")
        assert "details" in err or err["code"] == "unknown_field"


def test_raw_sim_config_accepts_minimal():
    model = RawSimConfig.model_validate(MIN_CFG)
    assert model.simulation.index.length == 60
    assert model.nodes[0].key == "N1"


def test_prepare_raw_config_keeps_surface_builder_fields():
    """API strip 経路でも surface の builder 受理フィールドが落ちないこと。"""
    cfg = {
        **MIN_CFG,
        "nodes": [{"key": "室内", "t": 20.0}, {"key": "外部", "t": 0.0}],
        "surfaces": [
            {
                "key": "室内->外部",
                "part": "wall",
                "area": 10.0,
                "u_value": 0.5,
                "nocturnal": [1.0, 2.0],
                "night_radiation": [3.0, 4.0],
                "comment": "wall note",
                "a_capacity": 1000.0,
                "SCC": 0.1,
                "SCR": 0.8,
                "epsilon": 0.9,
            }
        ],
    }
    data, warnings, _details = prepare_raw_config(cfg, unknown_keys="strip")
    surface = data["surfaces"][0]
    assert surface["nocturnal"] == [1.0, 2.0]
    assert surface["night_radiation"] == [3.0, 4.0]
    assert surface["comment"] == "wall note"
    assert surface["a_capacity"] == 1000.0
    assert surface["SCC"] == 0.1
    assert surface["SCR"] == 0.8
    assert not any("nocturnal" in w for w in warnings)


def test_prepare_then_build_keeps_nocturnal_branch():
    """prepare_raw_config → build_config 経由でも nocturnal ブランチが生成される。"""
    from app.builder import build_config

    cfg = {
        **MIN_CFG,
        "simulation": {
            "index": {
                "start": "2025-01-01T00:00:00Z",
                "end": "2025-01-01T00:02:00Z",
                "timestep": 60,
                "length": 2,
            }
        },
        "nodes": [{"key": "室内", "t": 20.0}, {"key": "外部", "t": 0.0}],
        "surfaces": [
            {
                "key": "室内->外部",
                "part": "wall",
                "area": 2.0,
                "u_value": 1.0,
                "epsilon": 0.9,
                "nocturnal": [10.0, 20.0],
            }
        ],
    }
    prepared, _, _ = prepare_raw_config(cfg, unknown_keys="strip")
    assert "nocturnal" in prepared["surfaces"][0]
    out = build_config(prepared, add_aircon=False, add_capacity=False)
    assert any(b.get("subtype") == "nocturnal_loss" for b in out.get("thermal_branches", []))


def test_unknown_keys_error_rejects_heat_source_extra_field():
    cfg = {
        **MIN_CFG,
        "nodes": [{"key": "N1", "t": 20.0}],
        "heat_source": [
            {"room": "N1", "generation_rate": 100.0, "typo_watt": 1},
        ],
    }
    with pytest.raises(UnknownFieldError) as exc:
        prepare_raw_config(cfg, unknown_keys="error")
    loc = exc.value.details[0]["loc"]
    assert "typo_watt" in loc
    assert "heat_source" in loc


def test_unknown_keys_error_rejects_ac_spec_extra_field():
    cfg = {
        **MIN_CFG,
        "nodes": [{"key": "室1", "t": 20.0}, {"key": "外気", "t": 0.0}],
        "aircon": [
            {
                "key": "AC1",
                "set": "室1",
                "outside": "外気",
                "pre_temp": 20.0,
                "mode": "HEATING",
                "ac_spec": {"Q": {"heating": {"rtd": 2.8}}, "catalog_typo": 1},
            }
        ],
    }
    with pytest.raises(UnknownFieldError) as exc:
        prepare_raw_config(cfg, unknown_keys="error")
    loc = exc.value.details[0]["loc"]
    assert "catalog_typo" in loc
    assert "ac_spec" in loc


def test_humidity_source_legacy_dict_is_normalized_to_list():
    cfg = {
        **MIN_CFG,
        "nodes": [{"key": "BR", "v": 20.0, "calc_x": True}],
        "humidity_source": {"BR_mx": {"set": "BR", "mx": 3.0e-5}},
    }
    data, warnings, _details = prepare_raw_config(cfg, unknown_keys="error")
    assert warnings == []
    assert isinstance(data["humidity_source"], list)
    assert data["humidity_source"][0]["room"] == "BR"
    assert data["humidity_source"][0]["generation_rate"] == 3.0e-5


def test_prepare_then_build_keeps_humidity_source_type():
    from app.builder import build_config

    cfg = {
        **MIN_CFG,
        "nodes": [{"key": "室1", "t": 20.0}, {"key": "外部", "t": 5.0}],
        "ventilation_branches": [
            {
                "key": "外部->室1",
                "type": "fixed_flow",
                "vol": 0.01,
                "humidity_generation": 1.0e-5,
                "humidity_source_type": "room_evaporation",
            }
        ],
    }
    prepared, warnings, _details = prepare_raw_config(cfg, unknown_keys="strip")
    assert prepared["ventilation_branches"][0]["humidity_source_type"] == "room_evaporation"
    assert not any("humidity_source_type" in w for w in warnings)
    out = build_config(prepared, add_aircon=False, add_capacity=False, add_surface=False)
    vent = next(b for b in out["ventilation_branches"] if b["key"].startswith("外部->室1"))
    assert vent["humidity_source_type"] == "room_evaporation"


def test_prepare_raw_config_rejects_invalid_humidity_source_type():
    cfg = {
        **MIN_CFG,
        "nodes": [{"key": "室1", "t": 20.0}, {"key": "外部", "t": 5.0}],
        "ventilation_branches": [
            {
                "key": "外部->室1",
                "type": "fixed_flow",
                "vol": 0.01,
                "humidity_source_type": "not_a_type",
            }
        ],
    }
    with pytest.raises(Exception):
        prepare_raw_config(cfg, unknown_keys="error")


def test_build_config_rejects_invalid_humidity_source_type():
    from app.builder import build_config

    cfg = {
        **MIN_CFG,
        "nodes": [{"key": "室1", "t": 20.0}, {"key": "外部", "t": 5.0}],
        "ventilation_branches": [
            {
                "key": "外部->室1",
                "type": "fixed_flow",
                "vol": 0.01,
                "humidity_source_type": "not_a_type",
            }
        ],
    }
    with pytest.raises(Exception, match="humidity_source_type"):
        build_config(cfg, add_aircon=False, add_capacity=False, add_surface=False)


@pytest.mark.parametrize("mode", [1, "from_humidity_change", "FromHumidityChange", "feedback_to_thermal", "FeedbackToThermal"])
def test_removed_latent_mode_rejected(mode):
    from app.schemas.config import SimulationCoupling

    with pytest.raises(ValueError, match="disabled.*from_phase_change"):
        SimulationCoupling(latent_coupling_mode=mode)


@pytest.mark.parametrize("mode", [0, 2, "disabled", "Disabled", "DISABLED", "from_phase_change", "FromPhaseChange"])
def test_supported_latent_modes(mode):
    from app.schemas.config import SimulationCoupling

    assert SimulationCoupling(latent_coupling_mode=mode).latent_coupling_mode == mode


@pytest.mark.parametrize("option", [
    {"response": {}}, {"layer_method": "response"}, {"response_method": "arx_rc"}, {"response_terms": 3},
])
def test_response_wall_rejected_even_when_stripping_unknown_keys(option):
    raw = {**MIN_CFG, "surfaces": [{"key": "A->B", "area": 2, "part": "wall", **option}]}
    with pytest.raises(ValueError, match="rc"):
        prepare_raw_config(raw, unknown_keys="strip")


@pytest.mark.parametrize("section, field, value", [
    ("index", "timestep", -60), ("index", "timestep", 0),
    ("index", "timestep", 0.5), ("index", "timestep", 4294967297),
    ("index", "length", 0), ("index", "length", 4294967297),
    ("node", "v", -1), ("branch", "conductance", -1),
    ("control", "min_on_timesteps", 4294967297),
    ("control", "min_off_seconds", 1e20),
    ("node", "min_on_timesteps", 4294967297),
    ("aircon", "min_off_timesteps", 4294967297),
    ("aircon", "min_on_seconds", 1e20),
])
def test_nonphysical_or_unrepresentable_input_returns_422(section, field, value):
    from copy import deepcopy

    cfg = deepcopy(MIN_CFG)
    if section == "index":
        cfg["simulation"]["index"][field] = value
    elif section == "control":
        cfg["simulation"]["control"] = {field: value}
    elif section == "node":
        cfg["nodes"][0][field] = value
    elif section == "aircon":
        cfg["aircon"] = [{"key": "AC", field: value}]
    else:
        cfg["thermal_branches"] = [{"key": "N1->void", field: value}]

    with TestClient(app) as client:
        response = client.post("/run", json={"config": cfg})
    assert response.status_code == 422, response.text
    assert field in response.text


def test_zero_volume_and_conductance_and_integral_seconds_allowed():
    from copy import deepcopy

    cfg = deepcopy(MIN_CFG)
    cfg["simulation"]["index"]["timestep"] = 60.0
    cfg["nodes"][0]["v"] = 0
    cfg["thermal_branches"] = [{"key": "N1->void", "conductance": 0}]
    model = RawSimConfig.model_validate(cfg)
    assert model.simulation.index.timestep == 60
    assert model.nodes[0].v == 0
    assert model.thermal_branches[0].conductance == 0
