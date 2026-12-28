"""Air-conditioning input contract shared by API and builder."""
import math
from typing import Any


# Source for the C++ constants. Run tools/generate_aircon_rules.py after edits.
LATENT_METHODS = ("rh95", "rh100", "none", "bf", "coil_aoaf", "aoaf", "literature", "ideal_coil")
SIMULTANEOUS_METHODS = ("none", "rh100", "ideal_coil")
BYPASS_KEYS = ("bf", "BF", "bypass_factor")
POSITIVE_KEYS = ("bf_reference_flow_rate", "Af", "Ao", "coil_face_area", "coil_surface_area")
MAX_BYPASS = 0.99


def validate_aircon_spec(node: dict[str, Any]) -> None:
    spec = node.get("ac_spec") or {}
    control = node.get("control_mode", "temperature_priority")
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
    if str(node.get("model", "")).upper() != "DUCT_CENTRAL":
        return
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
        for group, keys in {"Q": ("min", "mid", "rtd"), "P": ("rtd",),
                            "P_fan": ("rtd",), "V_inner": ("mid", "rtd", "dsgn")}.items():
            for key in keys:
                value = spec.get(group, {}).get(mode, {}).get(key)
                nonnegative = group == "P_fan" or (group == "Q" and key == "min")
                if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                        not math.isfinite(value) or (value < 0 if nonnegative else value <= 0)):
                    raise ValueError(f"DUCT_CENTRAL requires valid ac_spec.{group}.{mode}.{key}")
        q = spec["Q"][mode]
        if not q["min"] < q["mid"] < q["rtd"]:
            raise ValueError(f"ac_spec.Q.{mode} requires min < mid < rtd")
        if spec["P"][mode]["rtd"] <= spec["P_fan"][mode]["rtd"]:
            raise ValueError(f"ac_spec.P.{mode}.rtd must exceed P_fan.{mode}.rtd")
    if names & {"OFF", "0"} and node.get("vol_zero", 0) > 0:
        mode = "cooling" if "cooling" in spec.get("V_inner", {}) else "heating"
        for group, key in (("P_fan", "rtd"), ("V_inner", "dsgn")):
            value = spec.get(group, {}).get(mode, {}).get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not math.isfinite(value) or (value < 0 if group == "P_fan" else value <= 0)):
                raise ValueError(f"OFF ventilation requires ac_spec.{group}.{mode}.{key}")
