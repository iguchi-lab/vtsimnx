"""Reject retired wall inputs before unknown fields can be stripped."""
from typing import Any


def check_wall_fields(data: Any) -> Any:
    if not isinstance(data, dict):
        return data
    for key in ("layer_method", "surface_layer_method"):
        if data.get(key) not in (None, "rc"):
            raise ValueError(f"{key}={data[key]!r} is unsupported. Use 'rc' with layers.")
    if data.get("type") == "response_conduction":
        raise ValueError("response_conduction was removed. Use RC conductance and capacity branches.")
    for key in ("response", "response_method", "response_terms",
                "resp_a_src", "resp_b_src", "resp_c_src", "resp_a_tgt", "resp_b_tgt", "resp_c_tgt"):
        if key in data:
            raise ValueError(f"{key} was removed. Specify layers with layer_method='rc'.")
    return data
