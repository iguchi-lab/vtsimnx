"""Generate only the public Tokyo 2025 validation models."""
import json
from pathlib import Path
from scripts.paired_tokyo import verify_weather
from scripts.verify_tokyo_matrix import prepare, tokyo_annual

verify_weather()
weather = tokyo_annual.weather()
for system in ("ac4", "05p"):
    model = prepare(weather, system, 6, 1)
    sim = model["simulation"]
    sim.setdefault("coupling", {})["moist_enthalpy_enabled"] = False
    sim.setdefault("log", {})["verbosity"] = 0
    for control in ("fixed", "auto"):
        if control == "auto":
            for unit in model["nodes"]:
                if unit["type"] == "aircon":
                    unit.pop("pre_temp", None)
                    unit.update(heating_setpoint=20., cooling_setpoint=27., mode=[3]*9168,
                                control_mode="temperature_priority")
        with Path(f"{system}-{control}.json").open("w") as f:
            json.dump(model, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
