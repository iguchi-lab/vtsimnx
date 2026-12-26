"""
vtsimnx — 建築環境シミュレーション用 Python クライアント。

公開 API の安定性区分は ``vtsimnx.api_stability`` および ``docs/public_api.md`` を参照。
バージョン正本は ``pyproject.toml`` の ``project.version``（``vtsimnx.get_version()``）。
"""
from __future__ import annotations

from ._version import __version__ as __version__
from ._version import get_version as get_version
from . import units as units

# --- stable ---
from .run_calc import CalcRunResult as CalcRunResult
from .run_calc import RunCalcAPIError as RunCalcAPIError
from .run_calc import run_calc as run_calc
from .run_calc import wait_for_run as wait_for_run
from .artifacts import get_artifact_bytes as get_artifact_bytes
from .artifacts import get_artifact_file as get_artifact_file

# --- experimental (top-level re-export; 変更しうる) ---
from .run_calc import CaseResult as CaseResult
from .run_calc import run_many as run_many
from .window_rating import window_properties as window_properties
from .envelope_rating import envelope_performance as envelope_performance
from .archenv import calc_PMV as calc_PMV
from .archenv import calc_PPD as calc_PPD
from .archenv import calc_fungal_index as calc_fungal_index
from .archenv import ground_temperature_by_depth as ground_temperature_by_depth
from .archenv import make_wind as make_wind
from .archenv import nocturnal_gain_by_angles as nocturnal_gain_by_angles
from .archenv import solar_gain_by_angles as solar_gain_by_angles
from .archenv import solar_gain_by_angles_with_shade as solar_gain_by_angles_with_shade
from .archenv import sun_loc as sun_loc
from .utils.utils import index as index
from .utils.utils import read_csv as read_csv
from .utils.utils import read_hasp as read_hasp
from .utils.utils import read_json as read_json
from .materials import materials as materials
from . import schedule as schedule
from .models import standard_house as standard_house

__all_stable__ = [
    "__version__",
    "get_version",
    "units",
    "run_calc",
    "wait_for_run",
    "CalcRunResult",
    "RunCalcAPIError",
    "get_artifact_file",
    "get_artifact_bytes",
]

__all_experimental__ = [
    "run_many",
    "CaseResult",
    "envelope_performance",
    "window_properties",
    "sun_loc",
    "make_wind",
    "nocturnal_gain_by_angles",
    "solar_gain_by_angles",
    "solar_gain_by_angles_with_shade",
    "ground_temperature_by_depth",
    "calc_PMV",
    "calc_PPD",
    "calc_fungal_index",
    "read_json",
    "read_csv",
    "index",
    "read_hasp",
    "materials",
    "schedule",
    "standard_house",
]

__all__ = [
    *__all_stable__,
    *__all_experimental__,
]
