from typing import TypedDict, Literal, Any
from typing_extensions import NotRequired
from enum import Enum
import numpy as np

class NodeTypeEnum(str, Enum):
    AIRCON = "aircon"
    HRV = "hrv"
    CAPACITY = "capacity"
    NORMAL = "normal"


class NodeSubtypeEnum(str, Enum):
    SURFACE = "surface"
    INTERNAL = "internal"


class VentilationBranchTypeEnum(str, Enum):
    SIMPLE_OPENING = "simple_opening"
    GAP = "gap"
    FAN = "fan"
    FIXED_FLOW = "fixed_flow"
    PRESSURE_LOSS = "pressure_loss"


class ThermalBranchTypeEnum(str, Enum):
    CONDUCTANCE = "conductance"
    HEAT_GENERATION = "heat_generation"
    RESPONSE_CONDUCTION = "response_conduction"


# 湿気枝の移動種別。liquid_transport / sorption は将来用分類（現状は kΔx のみ）。
MoistureTransferType = Literal[
    "phase_change",
    "vapor_diffusion",
    "liquid_transport",
    "sorption",
]
MOISTURE_TRANSFER_TYPES: tuple[str, ...] = (
    "phase_change",
    "vapor_diffusion",
    "liquid_transport",
    "sorption",
)

# 換気枝の発湿分類。計算には使わず診断用。未指定は C++ 側で vapor_injection。
HumiditySourceType = Literal["vapor_injection", "room_evaporation", "external_source"]
HUMIDITY_SOURCE_TYPES: tuple[str, ...] = (
    "vapor_injection",
    "room_evaporation",
    "external_source",
)


class IndexType(TypedDict):
    start: str
    end: str
    timestep: int
    length: int


class ToleranceType(TypedDict):
    ventilation: float
    thermal: float  # 互換代表値（既定では空調温度差[K]と各用途の初期値）
    convergence: float
    aircon_temperature: NotRequired[float]  # 空調ON/OFF温度差 [K]
    aircon_restart_band: NotRequired[float]  # 固定の再起動ヒステリシス床 [K]
    thermal_balance: NotRequired[float]  # 1回の熱計算の熱収支RMSE合否 [W]（受理は coupling_temperature）
    thermal_linear_residual: NotRequired[float]  # DirectT 相対残差許容
    coupling_pressure: NotRequired[float]
    coupling_temperature: NotRequired[float]
    coupling_humidity: NotRequired[float]


class CalcFlagType(TypedDict):
    p: bool
    t: bool
    x: bool
    c: bool


class SimConfigType(TypedDict):
    index: IndexType
    tolerance: ToleranceType
    calc_flag: CalcFlagType
    log: NotRequired[dict[str, Any]]
    iteration: NotRequired[dict[str, Any]]
    control: NotRequired[dict[str, Any]]
    coupling: NotRequired[dict[str, Any]]
    thermal_solver: NotRequired[Literal["direct", "condensed"]]
    warmup: NotRequired[dict[str, Any]]
    max_inner_iteration: NotRequired[int]
    max_coupling_iteration: NotRequired[int]
    max_aircon_control_iteration: NotRequired[int]
    output_selection: NotRequired[dict[str, Literal[True] | list[str]]]
    wind_pressure_nodes: NotRequired[list[str]]  # 外壁風圧ノード。未指定は calc_p=false 全ノード、[] で継続無効
    concentration_basis: NotRequired[Literal["per_volume", "mixing_ratio"]]
    ventilation_balance: NotRequired[str]  # 省略は mass / 明示 "volume" は互換（#155）
    ventilation_density: NotRequired[Literal["dry", "moist"]]
    ventilation_opening_density: NotRequired[str]  # "upwind"（既定）/ "rho0"。mass のときだけ


class NodeType(TypedDict):
    key: str
    type: NodeTypeEnum
    subtype: NodeSubtypeEnum | None
    ref_node: str | None
    in_node: str | None
    set_node: str | None
    outside_node: str | None
    comment: str | None
    v: float | None
    beta: float | None
    calc_p: bool | None
    calc_t: bool | None
    calc_x: bool | None
    calc_c: bool | None
    p: np.ndarray | None
    t: np.ndarray | None
    x: np.ndarray | None
    c: np.ndarray | None
    pre_temp: float | None
    heating_setpoint: NotRequired[float]
    cooling_setpoint: NotRequired[float]
    control_mode: str
    min_on_timesteps: NotRequired[int]
    min_off_timesteps: NotRequired[int]
    min_on_seconds: NotRequired[float]
    min_off_seconds: NotRequired[float]
    max_overcooling: float
    min_coil_temperature: float
    reheat_cop: float
    pre_rh: float | None  # 室RHの評価・制御用設定値 [%]
    model: str | None
    mode: str | None
    ac_spec: dict | None
    # DUCT_CENTRAL: 熱処理負荷0のときの循環風量 [m³/s]（未指定は0）
    vol_zero: float | None
    # 湿気回路網（Phase1）
    # - moisture_capacity: 材料側ノードなどに与える湿気容量 [kg/(kg/kg)]
    # - moisture_capacity_unit:
    #     * 既定/省略: "J/(kg/kg')"（builder が内部単位へ変換）
    #     * "kg/(kg/kg)" を指定した場合、内部単位としてそのまま使用
    # - w: 材料側含湿状態（時系列）を保持する拡張フィールド
    moisture_capacity: float | None
    moisture_capacity_unit: str | None
    w: np.ndarray | None


class VentilationBranchType(TypedDict):
    key: str
    type: VentilationBranchTypeEnum
    subtype: str | None
    comment: str | None
    source: str
    target: str
    enable: list[bool]
    h_from: float
    h_to: float
    eta: float | None
    alpha: float | None
    area: float | None
    a: float | None
    n: float | None
    p_max: float | None
    q_max: float | None
    p1: float | None
    q1: float | None
    vol: float | None
    # pressure_loss 用:
    # - k_total を直接与えるか、
    # - friction_factor*length/diameter (+ zeta_total) で与える
    k_total: float | None
    friction_factor: float | None
    length: float | None
    diameter: float | None
    zeta_total: float | None
    humidity_generation: np.ndarray | None
    humidity_source_type: HumiditySourceType | None
    dust_generation: np.ndarray | None


class ThermalBranchType(TypedDict):
    key: str
    type: ThermalBranchTypeEnum
    subtype: str | None
    comment: str | None
    source: str
    target: str
    enable: list[bool]
    conductance: float | None
    u_value: float | None
    area: float | None
    heat_generation: np.ndarray | None
    # response_conduction 用（係数は配列）
    resp_a_src: np.ndarray | None
    resp_b_src: np.ndarray | None
    resp_c_src: np.ndarray | None
    resp_a_tgt: np.ndarray | None
    resp_b_tgt: np.ndarray | None
    resp_c_tgt: np.ndarray | None
    # 湿気回路網（Phase1）
    # source/target 間の湿気伝達コンダクタンス [kg/s]
    moisture_conductance: float | None
    # phase_change | vapor_diffusion | liquid_transport | sorption（未指定は C++ 側で phase_change）
    moisture_transfer_type: MoistureTransferType | None


