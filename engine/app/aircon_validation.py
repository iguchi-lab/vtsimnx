"""Air-conditioning input contract shared by API and builder."""
import math
from typing import Any


# Source for the C++ constants. Run tools/generate_aircon_rules.py after edits.
LATENT_METHODS = ("rh95", "rh100", "none", "bf", "coil_aoaf", "aoaf", "literature", "ideal_coil")
SIMULTANEOUS_METHODS = ("none", "rh100", "ideal_coil")
BYPASS_KEYS = ("bf", "BF", "bypass_factor")
POSITIVE_KEYS = ("bf_reference_flow_rate", "Af", "Ao", "coil_face_area", "coil_surface_area")
MAX_BYPASS = 0.99


# group, key, zero allowed, required for fan-only operation
DUCT_FIELDS = (
    ("Q", "min", True, False), ("Q", "mid", False, False), ("Q", "rtd", False, False),
    ("P", "rtd", False, False), ("P_fan", "rtd", True, True),
    ("V_inner", "mid", False, False), ("V_inner", "rtd", False, False),
    ("V_inner", "dsgn", False, True),
)
# Strictly increasing chains. Names are resolved during C++ generation.
DUCT_ORDER = (("Q.min", "Q.mid", "Q.rtd"), ("P_fan.rtd", "P.rtd"))


def _validate_duct_mode(spec: dict[str, Any], mode: str, *, fan_only: bool = False) -> None:
    values = {}
    for group, key, zero, fan in DUCT_FIELDS:
        if fan_only and not fan:
            continue
        value = spec.get(group, {}).get(mode, {}).get(key)
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                not math.isfinite(value) or (value < 0 if zero else value <= 0)):
            prefix = "OFF ventilation requires" if fan_only else "DUCT_CENTRAL requires valid"
            raise ValueError(f"{prefix} ac_spec.{group}.{mode}.{key}")
        values[f"{group}.{key}"] = value
    if fan_only:
        return
    for chain in DUCT_ORDER:
        if any(values[a] >= values[b] for a, b in zip(chain, chain[1:])):
            if chain[0] == "Q.min":
                raise ValueError(f"ac_spec.Q.{mode} requires min < mid < rtd")
            raise ValueError(f"ac_spec.P.{mode}.rtd must exceed P_fan.{mode}.rtd")


def _validate_coil_spec(spec: dict[str, Any], control: str) -> None:
    humidity_control = control in {"humidity_priority", "temperature_humidity"}
    ideal_room_load = control == "ideal_room_load"
    default = "ideal_coil" if humidity_control else "rh95"
    method = spec.get("latent_method", default)
    if not isinstance(method, str) or method.lower() not in LATENT_METHODS:
        raise ValueError(f"ac_spec.latent_method is invalid: {method!r}")
    method = method.lower()
    if control == "temperature_humidity" and method not in SIMULTANEOUS_METHODS:
        raise ValueError("temperature_humidity latent_method must be ideal_coil (none/rh100 aliases)")
    # ideal_room_load ignores latent_method (ideal T/RH loads); do not require coil models.
    if not humidity_control and not ideal_room_load and method == "ideal_coil":
        raise ValueError("latent_method=ideal_coil requires humidity control mode; use rh100 for temperature_priority")
    if "bf_flow_correction" in spec and not isinstance(spec["bf_flow_correction"], bool):
        raise ValueError("ac_spec.bf_flow_correction must be a boolean")
    for key in BYPASS_KEYS + POSITIVE_KEYS:
        if key not in spec:
            continue
        value = spec[key]
        finite = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        valid = finite and (0 <= value <= MAX_BYPASS if key in BYPASS_KEYS else value > 0)
        if not valid:
            raise ValueError(f"ac_spec.{key} is outside its physical range")


def _validate_duct_spec(node: dict[str, Any], spec: dict[str, Any]) -> None:
    modes = node.get("mode", "AUTO")
    if not isinstance(modes, list):
        modes = [modes]
    names = {str(m).upper() for m in modes}
    active = set()
    if names & {"HEATING", "1", "AUTO", "3"}:
        active.add("heating")
    if names & {"COOLING", "2", "AUTO", "3"}:
        active.add("cooling")
    for mode in active:
        _validate_duct_mode(spec, mode)
    if names & {"OFF", "0"} and node.get("vol_zero", 0) > 0:
        mode = "cooling" if "cooling" in spec.get("V_inner", {}) else "heating"
        _validate_duct_mode(spec, mode, fan_only=True)


def validate_aircon_spec(node: dict[str, Any]) -> None:
    spec = node.get("ac_spec") or {}
    _validate_coil_spec(spec, node.get("control_mode", "temperature_priority"))
    if str(node.get("model", "")).upper() == "DUCT_CENTRAL":
        _validate_duct_spec(node, spec)
