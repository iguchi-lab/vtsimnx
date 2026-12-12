from typing import TypedDict, List, Optional, Literal, Any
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
    coupling: NotRequired[dict[str, Any]]
    warmup: NotRequired[dict[str, Any]]
    max_inner_iteration: NotRequired[int]
    max_coupling_iteration: NotRequired[int]
    max_aircon_control_iteration: NotRequired[int]
    wind_pressure_nodes: NotRequired[List[str]]  # 外壁風圧ノード。未指定は calc_p=false 全ノード、[] で継続無効


class NodeType(TypedDict):
    key: str
    type: NodeTypeEnum
    subtype: Optional[NodeSubtypeEnum]
    ref_node: Optional[str]
    in_node: Optional[str]
    set_node: Optional[str]
    outside_node: Optional[str]
    comment: Optional[str]
    v: Optional[float]
    beta: Optional[float]
    calc_p: Optional[bool]
    calc_t: Optional[bool]
    calc_x: Optional[bool]
    calc_c: Optional[bool]
    p: Optional[np.ndarray]
    t: Optional[np.ndarray]
    x: Optional[np.ndarray]
    c: Optional[np.ndarray]
    pre_temp: Optional[float]
    control_mode: str
    max_overcooling: float
    min_coil_temperature: float
    reheat_cop: float
    pre_rh: Optional[float]  # 室RHの評価・制御用設定値 [%]
    model: Optional[str]
    mode: Optional[str]
    ac_spec: Optional[dict]
    # DUCT_CENTRAL: 熱処理負荷0のときの循環風量 [m³/s]（未指定は0）
    vol_zero: Optional[float]
    # 湿気回路網（Phase1）
    # - moisture_capacity: 材料側ノードなどに与える湿気容量 [kg/(kg/kg)]
    # - moisture_capacity_unit:
    #     * 既定/省略: "J/(kg/kg')"（builder が内部単位へ変換）
    #     * "kg/(kg/kg)" を指定した場合、内部単位としてそのまま使用
    # - w: 材料側含湿状態（時系列）を保持する拡張フィールド
    moisture_capacity: Optional[float]
    moisture_capacity_unit: Optional[str]
    w: Optional[np.ndarray]


class VentilationBranchType(TypedDict):
    key: str
    type: VentilationBranchTypeEnum
    subtype: Optional[str]
    comment: Optional[str]
    source: str
    target: str
    enable: List[bool]
    h_from: float
    h_to: float
    eta: Optional[float]
    alpha: Optional[float]
    area: Optional[float]
    a: Optional[float]
    n: Optional[float]
    p_max: Optional[float]
    q_max: Optional[float]
    p1: Optional[float]
    q1: Optional[float]
    vol: Optional[float]
    # pressure_loss 用:
    # - k_total を直接与えるか、
    # - friction_factor*length/diameter (+ zeta_total) で与える
    k_total: Optional[float]
    friction_factor: Optional[float]
    length: Optional[float]
    diameter: Optional[float]
    zeta_total: Optional[float]
    humidity_generation: Optional[np.ndarray]
    humidity_source_type: Optional[HumiditySourceType]
    dust_generation: Optional[np.ndarray]


class ThermalBranchType(TypedDict):
    key: str
    type: ThermalBranchTypeEnum
    subtype: Optional[str]
    comment: Optional[str]
    source: str
    target: str
    enable: List[bool]
    conductance: Optional[float]
    u_value: Optional[float]
    area: Optional[float]
    heat_generation: Optional[np.ndarray]
    # response_conduction 用（係数は配列）
    resp_a_src: Optional[np.ndarray]
    resp_b_src: Optional[np.ndarray]
    resp_c_src: Optional[np.ndarray]
    resp_a_tgt: Optional[np.ndarray]
    resp_b_tgt: Optional[np.ndarray]
    resp_c_tgt: Optional[np.ndarray]
    # 湿気回路網（Phase1）
    # source/target 間の湿気伝達コンダクタンス [kg/s]
    moisture_conductance: Optional[float]
    # phase_change | vapor_diffusion | liquid_transport | sorption（未指定は C++ 側で phase_change）
    moisture_transfer_type: Optional[MoistureTransferType]


