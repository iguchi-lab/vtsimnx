"""
builder 入力（raw_config）向けの段階的 Pydantic スキーマ。

OpenAPI に主要構造を出しつつ、未知キーは extra="allow" + 明示モードで制御する。
"""
from __future__ import annotations

from typing import Any, Literal, Sequence, TypeGuard, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.wall_model import check_wall_fields
from app.schemas.series_refs import resolve_series_refs
from app.schemas.units import (
    AREA_M2,
    CONCENTRATION,
    CONDUCTANCE_W_K,
    HEAT_RATE_W,
    HUMIDITY_RATIO,
    LENGTH_M,
    MOISTURE_GEN_KG_S,
    PRESSURE_PA,
    SOLAR_IRRADIANCE_W_M2,
    TEMPERATURE_C,
    THERMAL_MASS_J_K,
    TIME_S,
    U_VALUE_W_M2K,
    VOLUME_FLOW_M3_S,
    VOLUME_M3,
    field_extra,
)


UnknownKeysMode = Literal["strip", "error"]

# Engine time indices and existing duration input range use signed 32-bit integers.
MAX_TIMESTEPS = 2**31 - 1

# JSON 経由の時系列（スカラー or 配列）
ScalarOrSeries = Union[float, int, bool, list[float], list[int], list[bool], str, list[str]]


class _StrictExtraBase(BaseModel):
    """既知フィールドを OpenAPI に出し、未知キーは model_extra に保持する。"""

    model_config = ConfigDict(extra="allow", populate_by_name=True)


class SimulationIndex(_StrictExtraBase):
    start: str = Field(description="シミュレーション開始時刻（ISO8601 等）")
    end: str = Field(description="シミュレーション終了時刻")
    timestep: int = Field(
        gt=0, le=MAX_TIMESTEPS,
        description="正の整数秒の時間刻み",
        json_schema_extra=field_extra(TIME_S),
    )
    length: int = Field(gt=0, le=MAX_TIMESTEPS, description="ステップ数")


class SimulationTolerance(_StrictExtraBase):
    ventilation: float | None = Field(
        default=None,
        description="圧力/換気残差許容 [m³/s]",
        json_schema_extra=field_extra(VOLUME_FLOW_M3_S),
    )
    thermal: float | None = Field(
        default=None,
        description="互換の代表値。未指定の用途別キーへコピーする。従来どおり必須",
    )
    convergence: float | None = Field(default=None, description="連成反復の収束許容。coupling_* が未指定・0以下のときに使う")
    aircon_temperature: float | None = Field(
        default=None,
        description="空調 ON/OFF の温度差判定の許容 [K]",
    )
    aircon_restart_band: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="停止後の再起動ヒステリシス床 [K]。有限の非負値を明示すると全時間ステップで固定し、0で床なし。未指定時は通常暖房0.1、その他0.01",
    )
    thermal_balance: float | None = Field(
        default=None,
        description="1回の熱計算の熱収支 RMSE の合否許容 [W]。採用状態の受理は coupling_temperature による温度欠損で判定する",
        json_schema_extra=field_extra(HEAT_RATE_W),
    )
    thermal_linear_residual: float | None = Field(
        default=None,
        description="DirectT 線形残差の相対許容 max|Ax-b|/max(1,|b|)",
    )
    coupling_pressure: float | None = Field(
        default=None,
        description="連成反復の圧力変化の停止判定 [Pa]。未指定・0以下は convergence",
        json_schema_extra=field_extra(PRESSURE_PA),
    )
    coupling_temperature: float | None = Field(
        default=None,
        description="連成反復の温度変化の停止判定 [K]。未指定・0以下は convergence",
    )
    coupling_humidity: float | None = Field(
        default=None,
        description="連成反復の湿度変化の停止判定 [kg/kg]。未指定・0以下は convergence",
    )


class SimulationCalcFlag(_StrictExtraBase):
    p: bool | None = Field(default=None, description="圧力（換気）計算の全体 ON/OFF。builder が自動設定する")
    t: bool | None = Field(default=None, description="温度（熱）計算の全体 ON/OFF。builder が自動設定する")
    x: bool | None = Field(default=None, description="湿度計算の全体 ON/OFF。nodes[].calc_x と組み合わせる")
    c: bool | None = Field(default=None, description="濃度計算の全体 ON/OFF。nodes[].calc_c と組み合わせる")


class SimulationLog(_StrictExtraBase):
    verbosity: int | None = Field(description="ログの詳細度。0 silent、1 normal（既定）、2 verbose、3 debug", default=None, strict=True, ge=0, le=3)


class SimulationIteration(_StrictExtraBase):
    max_inner: int | None = Field(description="内側連成の反復上限。既定100", default=None, strict=True, gt=0)
    max_coupling: int | None = Field(description="連成反復の上限。既定は max_inner", default=None, strict=True, gt=0)
    max_aircon_control: int | None = Field(description="空調制御の外側反復の上限。既定は max_inner", default=None, strict=True, gt=0)


class SimulationCoupling(_StrictExtraBase):
    moisture_enabled: bool | None = Field(default=None, description="換気・熱・湿気の3回路網連成。既定 true")
    humidity_relaxation: float | None = Field(description="湿度の緩和係数。既定1.0", default=None, gt=0, le=1, allow_inf_nan=False)
    temperature_relaxation: float | None = Field(description="温度 Picard 緩和の上限（振動時はさらに下げる）。既定1.0", default=None, gt=0, le=1, allow_inf_nan=False)
    latent_relaxation: float | None = Field(description="潜熱フィードバックの緩和。既定0.5", default=None, gt=0, le=1, allow_inf_nan=False)
    latent_coupling_mode: Union[Literal[0, 2], Literal["disabled", "Disabled", "DISABLED", "from_phase_change", "FromPhaseChange"]] | None = Field(default=None, description="潜熱→熱の連成。disabled（既定, 0）/ from_phase_change（2）。from_humidity_change（1）は廃止で入力エラー")
    latent_absolute_tolerance_w: float | None = Field(description="潜熱源の収束の絶対許容 [W]。|ΔQ| ≤ abs + rel·max(|Q_old|,|Q_new|)。既定1.0", default=None, ge=0, allow_inf_nan=False)
    latent_relative_tolerance: float | None = Field(description="潜熱源の収束の相対許容。既定1e-3", default=None, ge=0, allow_inf_nan=False)
    moist_enthalpy_enabled: bool | None = Field(default=None, description="換気移流・空気蓄熱・空調処理を湿り空気エンタルピーで解く。既定 false")
    humidity_solver_max_iter: int | None = Field(description="廃止予定。直接法のため無視する（警告）", default=None, strict=True, gt=0)
    humidity_solver_tolerance: float | None = Field(description="湿気の直接法の残差許容。既定1e-9", default=None, gt=0, allow_inf_nan=False)

    @field_validator("latent_coupling_mode", mode="before")
    @classmethod
    def reject_removed_latent_mode(cls, value: Any) -> Any:
        if value in (1, "from_humidity_change", "FromHumidityChange", "feedback_to_thermal", "FeedbackToThermal"):
            raise ValueError(
                "from_humidity_change は廃止しました。既定は disabled (0)、材料の相変化は "
                "from_phase_change (2)、換気潜熱は disabled と moist_enthalpy_enabled=true を指定してください。"
            )
        return value


def validate_duration_seconds(fields: BaseModel, timestep: int) -> None:
    for name in ("min_on_seconds", "min_off_seconds", "control_interval_seconds"):
        seconds = getattr(fields, name, None)
        if seconds is not None and seconds / timestep > MAX_TIMESTEPS:
            raise ValueError(f"{name}: duration exceeds {MAX_TIMESTEPS} timesteps")


class SimulationControl(_StrictExtraBase):
    min_on_timesteps: int | None = Field(
        default=None,
        ge=0,
        le=MAX_TIMESTEPS,
        strict=True,
        description="空調の最小 ON 継続 [timesteps]。0 または未指定で無効",
    )
    min_off_timesteps: int | None = Field(
        default=None,
        ge=0,
        le=MAX_TIMESTEPS,
        strict=True,
        description="空調の最小 OFF 継続 [timesteps]。0 または未指定で無効",
    )
    min_on_seconds: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="最小 ON 継続 [s]。timestep から step 数へ切り上げ。min_on_timesteps と併用不可",
        json_schema_extra=field_extra(TIME_S),
    )
    min_off_seconds: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="最小 OFF 継続 [s]。min_off_timesteps と併用不可",
        json_schema_extra=field_extra(TIME_S),
    )
    control_interval_timesteps: int | None = Field(
        default=None,
        ge=0,
        le=MAX_TIMESTEPS,
        strict=True,
        description="ON/OFF 制御の間引き [timesteps]。2 以上で index%%interval==0 のステップのみ再評価",
    )
    control_interval_seconds: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="制御間引き [s]。control_interval_timesteps と併用不可",
        json_schema_extra=field_extra(TIME_S),
    )


class SimulationWarmup(_StrictExtraBase):
    start: str = Field(description="助走開始日（MM-DD）。典型年のこの日以降を先頭に付けてから解く")
    steps: int | None = Field(default=None, strict=True, ge=1, description="builder が埋める助走ステップ数")
    eval_start: str | None = Field(default=None, description="評価開始時刻（助走適用前の index.start）")
    eval_length: int | None = Field(default=None, strict=True, ge=1, description="評価期間のステップ数")


class SimulationSection(_StrictExtraBase):
    index: SimulationIndex = Field(description="計算期間と時間刻み")
    tolerance: SimulationTolerance | None = Field(default=None, description="収束・合否の許容値")
    calc_flag: SimulationCalcFlag | None = Field(default=None, description="計算対象の全体フラグ。builder が自動設定するため入力では省略可")
    log: SimulationLog | None = Field(default=None, description="ログ設定")
    iteration: SimulationIteration | None = Field(default=None, description="反復上限")
    coupling: SimulationCoupling | None = Field(default=None, description="連成の設定")
    control: SimulationControl | None = Field(
        default=None,
        description="空調 ON/OFF の最小継続時間と制御間引き（既定はすべて無効）",
    )
    thermal_solver: Literal["direct", "condensed"] | None = Field(
        default=None, description="熱の解法。省略時は空調機の有無によらず温度未知数が768以上で壁体層が90%以上なら condensed、それ以外は direct。明示指定を優先"
    )
    warmup: SimulationWarmup | None = Field(default=None, description="助走。文字列 'MM-DD' は start の短縮形")
    max_inner_iteration: int | None = Field(description="旧形式。iteration があれば max_inner は iteration を優先", default=None, strict=True, gt=0)
    max_coupling_iteration: int | None = Field(description="旧形式。iteration の同名値より後に読まれ上書きする", default=None, strict=True, gt=0)
    max_aircon_control_iteration: int | None = Field(description="旧形式。iteration の同名値より後に読まれ上書きする", default=None, strict=True, gt=0)
    output_selection: dict[str, Literal[True] | list[str]] | None = Field(
        default=None,
        description="出力系列名と全列指定（true）または節点・枝などのキー配列。省略時は全出力。",
    )
    wind_pressure_nodes: list[str] | None = Field(
        default=None,
        description="風圧継続の対象とする固定圧ノード。未指定なら行き止まり除去前の calc_p=false 全ノード、空配列で無効"
        "空配列で風圧継続を無効化する。",
    )
    concentration_basis: Literal["per_volume", "mixing_ratio"] | None = Field(
        default=None,
        description="濃度の基準。per_volume（既定）は実体積あたり、mixing_ratio は ppm 等の乾き空気基準混合比",
    )
    ventilation_balance: Literal["volume", "mass"] | None = Field(
        default=None,
        description="換気の圧力収支と熱・湿気の移流。キー省略は mass（質量流量収支・移流 ρ(T_風上)·Q）。"
        "volume は互換用の体積流量収支・移流 ρ0·Q（指定風量は ρ0·vol）（#155）",
    )
    ventilation_density: Literal["dry", "moist"] | None = Field(
        default=None, description="dry（既定）または moist（湿り空気の浮力・乾き空気質量収支）。moist は質量収支・風上密度のみ"
    )
    ventilation_opening_density: Literal["upwind", "rho0"] | None = Field(
        default=None,
        description="ventilation_balance=mass のときだけ指定可。開口・圧損の係数の密度。upwind（既定）は風上 ρ(T)、rho0 は 1.2 kg/m³",
    )

    @field_validator("warmup", mode="before")
    @classmethod
    def _coerce_warmup(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"start": value}
        return value

    @model_validator(mode="after")
    def _control_duration_range(self) -> "SimulationSection":
        if self.control is not None:
            validate_duration_seconds(self.control, self.index.timestep)
        return self

    @model_validator(mode="after")
    def _opening_density_requires_mass(self) -> "SimulationSection":
        if self.ventilation_opening_density is not None and self.ventilation_balance == "volume":
            raise ValueError(
                "simulation.ventilation_opening_density は ventilation_balance='volume' では指定できません"
            )
        if self.ventilation_density == "moist" and (self.ventilation_balance == "volume" or self.ventilation_opening_density == "rho0"):
            raise ValueError("moist ventilation_density requires mass balance and upwind density")
        return self


class _UnitTiming(_StrictExtraBase):
    min_on_timesteps: int | None = Field(
        default=None,
        ge=0,
        le=MAX_TIMESTEPS,
        strict=True,
        description="この機器の最小 ON 継続 [timesteps]。未指定なら simulation.control を継承",
    )
    min_off_timesteps: int | None = Field(
        default=None,
        ge=0,
        le=MAX_TIMESTEPS,
        strict=True,
        description="この機器の最小 OFF 継続 [timesteps]",
    )
    min_on_seconds: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="最小 ON 継続 [s]。min_on_timesteps と併用不可",
        json_schema_extra=field_extra(TIME_S),
    )
    min_off_seconds: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="最小 OFF 継続 [s]",
        json_schema_extra=field_extra(TIME_S),
    )


class NodeModel(_UnitTiming):
    key: str = Field(description="ノード名（必須、void は禁止）。|| でコメント、&& で複合キー")
    type: str | None = Field(default=None, description="ノードタイプ。例: normal, layer, capacity, aircon。raw では省略可（builder が normal を補完）")
    subtype: str | None = Field(default=None, description="サブタイプ。例: surface, internal")
    comment: str | None = Field(default=None, description="コメント")
    t: ScalarOrSeries | None = Field(
        default=None, description="温度。初期値または時系列。熱・換気枝に接続し未指定なら20", json_schema_extra=field_extra(TEMPERATURE_C)
    )
    p: ScalarOrSeries | None = Field(
        default=None, description="圧力。初期値または時系列。換気枝に接続し未指定なら0", json_schema_extra=field_extra(PRESSURE_PA)
    )
    x: ScalarOrSeries | None = Field(
        default=None,
        description="絶対湿度。calc_x=false では時系列の境界値、calc_x=true では初期値（一定の配列は初期値に畳み、変化する配列は拒否）",
        json_schema_extra=field_extra(HUMIDITY_RATIO),
    )
    c: ScalarOrSeries | None = Field(
        default=None, description="濃度。calc_c=false では時系列の境界値、calc_c=true では初期値（一定の配列は初期値に畳み、変化する配列は拒否）", json_schema_extra=field_extra(CONCENTRATION)
    )
    calc_t: bool | None = Field(default=None, description="温度を未知数として解く")
    calc_p: bool | None = Field(default=None, description="圧力を未知数として解く")
    calc_x: bool | None = Field(default=None, description="絶対湿度を未知数として解く。空調ノードは false（吹出湿度の境界）")
    calc_c: bool | None = Field(default=None, description="濃度を未知数として解く。true のノードだけが concentration_c の出力対象")
    v: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, description="気積。湿気・濃度有効時に未指定なら0。v だけでは熱容量枝は生成されない", json_schema_extra=field_extra(VOLUME_M3)
    )
    beta: ScalarOrSeries | None = Field(
        default=None, description="沈着・一次減衰率。calc_flag.c=true かつ calc_c=true のノードで使用", json_schema_extra=field_extra("1/s")
    )
    thermal_mass: float | None = Field(
        default=None,
        description="builder が容量ノード・容量枝へ展開する総熱容量（空気分を含めて指定）",
        json_schema_extra=field_extra(THERMAL_MASS_J_K),
    )
    moisture_capacity: float | None = Field(default=None, description="builder が材料側の追加節点へ展開する付加湿気容量。単位は moisture_capacity_unit")
    moisture_time_constant_s: float | None = Field(default=None, gt=0, allow_inf_nan=False, description="空気湿度固定時の材料応答時定数 [s]。省略時は計算刻み")
    moisture_capacity_unit: str | None = Field(default=None, description="湿気容量の入力単位。\"J/(kg/kg')\"（既定）または \"kg/(kg/kg)\"")
    w: ScalarOrSeries | None = Field(default=None, description="材料状態。calc_x=true では初期値（一定の配列は初期値に畳み、変化する配列は拒否）。湿気求解後は current_x に追従")
    ref_node: str | None = Field(default=None, description="参照ノード（nodes[].key）")
    in_node: str | None = Field(default=None, description="solver 形式の空調ノード: 吸込ノード")
    set_node: str | None = Field(default=None, description="solver 形式の空調ノード: 温度制御対象ノード")
    outside_node: str | None = Field(default=None, description="solver 形式の空調ノード: 外気状態の参照ノード")
    heating_setpoint: float | None = Field(
        default=None, description="AUTO 暖房設定温度（冷房設定と対で指定）", json_schema_extra=field_extra(TEMPERATURE_C),
    )
    cooling_setpoint: float | None = Field(
        default=None, description="AUTO 冷房設定温度（暖房設定より高い値）", json_schema_extra=field_extra(TEMPERATURE_C),
    )
    pre_temp: ScalarOrSeries | None = Field(
        default=None,
        description="空調の要求設定温度。type=aircon で暖房・冷房の両設定を指定する場合を除き必須",
        json_schema_extra=field_extra(TEMPERATURE_C),
    )
    control_mode: Literal[
        "temperature_priority", "humidity_priority", "temperature_humidity", "ideal_room_load"
    ] = Field(default="temperature_priority", description="室温・室湿度の制御方式。temperature_priority（既定）/ humidity_priority / temperature_humidity / ideal_room_load")
    max_overcooling: float | None = Field(default=None, ge=0.0, allow_inf_nan=False, description="湿度優先時の許容過冷却幅 [K]（有限の非負値）。省略時 2.0。temperature_humidity では使わない")
    min_coil_temperature: float = Field(default=5.0, ge=0.0, le=20.0, description="冷却コイルの最低温度 [℃]。BF・Ao/Afでは温度優先にも適用")
    reheat_cop: float = Field(default=1.0, gt=0.0, description="温湿度満足時の再熱COP（既定は電気ヒーター）")
    pre_rh: ScalarOrSeries | None = Field(
        default=None,
        description="室RHの評価・制御目標（%）。温度優先では未達評価のみ、湿度優先・温湿度満足・ideal_room_loadでは冷房時必須",
        json_schema_extra=field_extra("%"),
    )
    model: str | None = Field(default=None, description="空調の能力・COP モデル。CRIEPI / RAC / DUCT_CENTRAL / LATENT_EVALUATE。未指定時 RAC")
    mode: ScalarOrSeries | None = Field(default=None, description="空調の運転モード。OFF / HEATING / COOLING / AUTO の定数または時系列")
    ac_spec: AcSpecModel | None = Field(default=None, description="空調の機器性能")
    vol_zero: float | None = Field(
        default=None,
        description="停止・熱処理負荷0時の循環風量（DUCT_CENTRAL）。未指定は0。送風時はファン電力を計上",
        json_schema_extra=field_extra(VOLUME_FLOW_M3_S),
    )


class VentilationBranchModel(_StrictExtraBase):
    key: str = Field(description="ブランチ名（必須）。A->B->C でチェーン展開")
    type: str | None = Field(default=None, description="ブランチタイプ。simple_opening / gap / fan / fixed_flow / pressure_loss")
    subtype: str | None = Field(default=None, description="サブタイプ")
    comment: str | None = Field(default=None, description="コメント")
    source: str | None = Field(default=None, description="ソースノード（nodes[].key）。流量は source→target を正とする")
    target: str | None = Field(default=None, description="ターゲットノード（nodes[].key）")
    enable: Union[bool, list[bool]] | None = Field(default=None, description="有効フラグ（定数または時系列）")
    h_from: float | None = Field(
        default=None, description="出発点高さ（各ノードの圧力基準面から。基準面を統一する）", json_schema_extra=field_extra(LENGTH_M)
    )
    h_to: float | None = Field(
        default=None, description="到達点高さ（各ノードの圧力基準面から。基準面を統一する）", json_schema_extra=field_extra(LENGTH_M)
    )
    eta: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False, description="除塵効率 [-]。0 以上 1 以下")
    alpha: float | None = Field(
        default=None, description="流量係数（simple_opening）", json_schema_extra=field_extra("-")
    )
    area: float | None = Field(
        default=None, description="開口面積（simple_opening、pressure_loss）", json_schema_extra=field_extra(AREA_M2)
    )
    a: float | None = Field(default=None, description="隙間の流量係数 [m³/(s·Pa^(1/n))]（gap）。開口率ではない")
    n: float | None = Field(default=None, description="隙間の指数（gap。式では逆数を使用）")
    p_max: float | None = Field(
        default=None, description="最大静圧", json_schema_extra=field_extra(PRESSURE_PA)
    )
    q_max: float | None = Field(default=None, description="最大風量 [m³/s]（fan）")
    p1: float | None = Field(default=None, description="PQ の中間点の静圧 [Pa]（fan）")
    q1: float | None = Field(default=None, description="PQ の中間点の風量 [m³/s]（fan）")
    vol: ScalarOrSeries | None = Field(
        default=None,
        description="固定風量（fixed_flow）。builder も換算しない。例: 30 m³/h → 30/3600",
        json_schema_extra=field_extra(VOLUME_FLOW_M3_S),
    )
    k_total: float | None = Field(default=None, description="合成圧損係数（pressure_loss）")
    friction_factor: float | None = Field(default=None, description="摩擦係数 λ（pressure_loss）")
    lambda_: float | None = Field(description="friction_factor の別名（pressure_loss）", default=None, alias="lambda")
    length: float | None = Field(
        description="要素長（pressure_loss）",
        default=None, json_schema_extra=field_extra(LENGTH_M)
    )
    diameter: float | None = Field(
        description="水力直径（pressure_loss）",
        default=None, json_schema_extra=field_extra(LENGTH_M)
    )
    zeta_total: float | None = Field(default=None, description="局所損失係数の合計（pressure_loss、任意）")
    humidity_generation: ScalarOrSeries | None = Field(
        default=None,
        description="target への発湿源",
        json_schema_extra=field_extra(MOISTURE_GEN_KG_S),
    )
    humidity_source_type: Literal["vapor_injection", "room_evaporation", "external_source"] | None = Field(
        default=None,
        description="発湿の分類（湿りエンタルピー方式で発湿熱に反映）。"
        "vapor_injection / room_evaporation / external_source。未指定はソルバ既定 vapor_injection",
    )
    dust_generation: ScalarOrSeries | None = Field(default=None, description="target への発塵源（濃度単位に合わせる）")


class _WallInput(_StrictExtraBase):
    @model_validator(mode="before")
    @classmethod
    def validate_wall_model(cls, data: Any) -> Any:
        return check_wall_fields(data)


class ThermalBranchModel(_WallInput):
    key: str = Field(description="ブランチ名（必須）")
    type: str | None = Field(default=None, description="ブランチタイプ。例: conductance, heat_generation")
    subtype: str | None = Field(default=None, description="サブタイプ。例: convection, conduction, radiation, solar_gain")
    comment: str | None = Field(default=None, description="コメント")
    source: str | None = Field(default=None, description="ソースノード（nodes[].key）")
    target: str | None = Field(default=None, description="ターゲットノード（nodes[].key）")
    enable: Union[bool, list[bool]] | None = Field(default=None, description="有効フラグ（定数または時系列）")
    conductance: float | None = Field(
        default=None,
        ge=0, allow_inf_nan=False,
        description="熱コンダクタンス",
        json_schema_extra=field_extra(CONDUCTANCE_W_K),
    )
    u_value: float | None = Field(
        default=None,
        description="面積当たり熱コンダクタンス。conductance = u_value * area",
        json_schema_extra=field_extra(U_VALUE_W_M2K),
    )
    area: float | None = Field(
        default=None, description="面積", json_schema_extra=field_extra(AREA_M2)
    )
    heat_generation: ScalarOrSeries | None = Field(
        default=None,
        description="target への発熱源",
        json_schema_extra=field_extra(HEAT_RATE_W),
    )
    moisture_conductance: float | None = Field(default=None, description="湿気コンダクタンス")
    moisture_transfer_type: Literal["phase_change", "vapor_diffusion", "liquid_transport", "sorption"] | None = Field(
        default=None,
        description=(
            "湿気移動種別。phase_change のみ潜熱診断対象。"
            "liquid_transport / sorption は将来用分類（現状は kΔx のみ）。"
        ),
    )


class SurfaceLayerModel(_StrictExtraBase):
    lambda_: float | None = Field(
        default=None,
        alias="lambda",
        description="熱伝導率",
        json_schema_extra=field_extra("W/(m·K)"),
    )
    t: float | None = Field(
        default=None, description="層の実厚さ（m で指定。mm で入れると容量が約1000倍）", json_schema_extra=field_extra(LENGTH_M)
    )
    v_capa: float | None = Field(
        default=None,
        description="容積比熱",
        json_schema_extra=field_extra("J/(m3·K)"),
    )
    air_layer: bool | None = Field(default=None, description="中空層として展開（thermal_resistance と t>0 が必要）")
    ventilated_air_layer: bool | None = Field(default=None, description="通気層として展開（中心節点を追加）。air_layer と併用不可")
    thermal_resistance: float | None = Field(
        default=None,
        description="熱抵抗",
        json_schema_extra=field_extra("m2·K/W"),
    )
    r_value: float | None = Field(default=None, description="thermal_resistance の別名")
    r: float | None = Field(default=None, description="thermal_resistance の別名")
    air_v_capa: float | None = Field(default=None, description="中空層・通気層の空気の体積熱容量 [J/(m³·K)]。既定1298")
    alpha_c1: float | None = Field(default=None, description="通気層の左端–中心の対流熱伝達率 [W/(m²·K)]。既定4.4")
    alpha_c2: float | None = Field(default=None, description="通気層の中心–右端の対流熱伝達率 [W/(m²·K)]。既定4.4")
    alpha_r: float | None = Field(default=None, description="通気層の両端間の放射熱伝達率 [W/(m²·K)]。既定4.7")


class SurfaceModel(_WallInput):
    whole_window_u: float | None = Field(default=None, gt=0, description="窓全体の熱貫流率（両側の表面抵抗込み）", json_schema_extra=field_extra(U_VALUE_W_M2K))
    key: str = Field(description="「室A->室B」の2端子（必須）。|| 以降はコメント。層は室A側から並べる")
    part: str | None = Field(default=None, description="室A側の部位（必須）。wall / floor / ceiling / glass（window は glass）。floor の反対側は ceiling")
    area: float | None = Field(
        default=None, description="面積", json_schema_extra=field_extra(AREA_M2)
    )
    layers: list[SurfaceLayerModel] | None = Field(default=None, description="層構成（室A側→室B側）。省略時は u_value")
    u_value: float | None = Field(
        default=None,
        description="layers 省略時の表面間コンダクタンス/面積。表面抵抗を含む部位全体の熱貫流率ではない",
        json_schema_extra=field_extra(U_VALUE_W_M2K),
    )
    alpha_i: float | None = Field(default=None, description="室A側の対流熱伝達率 [W/(m²·K)]。既定4.4（whole_window_u では 1/0.11）")
    alpha_o: float | None = Field(default=None, description="室B側の対流熱伝達率 [W/(m²·K)]。既定20.3（whole_window_u では 1/0.04）")
    layer_method: str | None = Field(default=None, description="壁モデル。rc。未指定は builder.surface_layer_method")
    solar: ScalarOrSeries | None = Field(
        default=None,
        description="日射取得",
        json_schema_extra=field_extra(SOLAR_IRRADIANCE_W_M2),
    )
    nocturnal: ScalarOrSeries | None = Field(
        default=None,
        description="夜間放射（推奨キー）",
        json_schema_extra=field_extra(SOLAR_IRRADIANCE_W_M2),
    )
    night_radiation: ScalarOrSeries | None = Field(
        default=None,
        description="夜間放射（互換キー）",
        json_schema_extra=field_extra(SOLAR_IRRADIANCE_W_M2),
    )
    eta: float | None = Field(default=None, description="日射吸収率（ガラスでは SCR 未指定時の値）")
    epsilon: float | None = Field(default=None, description="長波放射率")
    comment: str | None = Field(default=None, description="コメント")
    a_capacity: float | None = Field(default=None, description="u_value の面の面積当たり熱容量 [J/(m²·K)]。両表面へ1/2ずつ。既定0")
    SCC: float | None = Field(default=None, description="窓透過日射のうち室空気へ入る割合。既定0")
    SCR: float | None = Field(default=None, description="窓透過日射のうち室内表面へ配る割合。既定は eta、無ければ0.8")
    scc: float | None = Field(default=None, description="SCC の別名")
    scr: float | None = Field(default=None, description="SCR の別名")
    scr_distribution: Literal["simheat"] | None = Field(
        default=None,
        description=(
            "窓透過日射の SCR 室内配分の明示（省略時も同じ）。"
            "'simheat' のみ可。床50%/その他50%を面積×吸収率で按分し ΣQi=Qrad を保存。"
            "受熱面 eta で放射をさらに減衰させる旧配分は不可。"
        ),
    )


POWER_KW = "kW"


class CapacityRatingModel(_StrictExtraBase):
    """min/mid/rtd/max/dsgn。Q/P では kW、V_inner/V_outer では m³/s。"""

    min: float | None = Field(default=None, description="最小（カタログ。性能同定用で、ON/OFF・風量床には使わない）")
    mid: float | None = Field(default=None, description="中間")
    rtd: float | None = Field(default=None, description="定格")
    max: float | None = Field(default=None, description="最大")
    dsgn: float | None = Field(default=None, description="設計値（V_inner.dsgn は m³/s）")


class ModeCapacityModel(_StrictExtraBase):
    cooling: CapacityRatingModel | None = Field(default=None, description="冷房")
    heating: CapacityRatingModel | None = Field(default=None, description="暖房")


class MinProcessModel(_StrictExtraBase):
    heating: float | None = Field(
        default=None,
        description="制御用最低処理能力",
        json_schema_extra=field_extra(POWER_KW),
    )
    cooling: float | None = Field(
        default=None,
        description="制御用最低処理能力",
        json_schema_extra=field_extra(POWER_KW),
    )


class AcSpecModel(_StrictExtraBase):
    """
    空調機器仕様。カタログ値（Q/P/V_*）と制御用 min_process を分離する。
    モデル種別ごとの必須キーは OpenAPI description と aircon_control.md を参照。
    """

    Q: ModeCapacityModel | None = Field(default=None, description="能力 [kW]")
    P: ModeCapacityModel | None = Field(default=None, description="消費電力 [kW]")
    P_fan: ModeCapacityModel | None = Field(default=None, description="ファン消費電力 [kW]")
    V_inner: ModeCapacityModel | None = Field(default=None, description="室内機風量 [m³/s]")
    V_outer: ModeCapacityModel | None = Field(default=None, description="室外機風量 [m³/s]")
    min_process: MinProcessModel | None = Field(
        default=None,
        description="制御用最低処理能力 [kW]。カタログ Q.min とは独立",
    )
    latent_method: str | None = Field(
        default=None,
        description="潜熱処理方式: rh95 / bf / coil_aoaf / rh100（none同義）。湿度優先は各方式または ideal_coil（省略時）、温湿度満足は ideal_coil",
    )
    bf: float | None = Field(default=None, description="潜熱BF法の基準風量でのバイパスファクター。全別名を省略した場合は0.1")
    BF: float | None = Field(default=None, description="bfの別名。明示値を優先し、省略時に0.1を使用")
    bypass_factor: float | None = Field(default=None, description="bfの別名。明示値を優先し、省略時に0.1を使用")
    bf_reference_flow_rate: float | None = Field(
        default=None, description="BFの基準風量 [m³/s]。省略時はV_inner.cooling.rtd。両方なければ固定BF",
        json_schema_extra=field_extra(VOLUME_FLOW_M3_S),
    )
    bf_flow_correction: bool | None = Field(
        default=None, description="基準風量によるBF補正。省略時true。falseで従来の固定BF",
    )
    Af: float | None = Field(description="コイル前面面積（coil_aoaf）。既定0.133", default=None, json_schema_extra=field_extra(AREA_M2))
    coil_face_area: float | None = Field(description="Af の別名", default=None, json_schema_extra=field_extra(AREA_M2))
    Ao: float | None = Field(description="コイル有効表面積（coil_aoaf）。既定4.84", default=None, json_schema_extra=field_extra(AREA_M2))
    coil_surface_area: float | None = Field(description="Ao の別名", default=None, json_schema_extra=field_extra(AREA_M2))
    dualcompressor: bool | None = Field(default=None, description="容量可変型の切り替え（RAC）")
    max_heat_capacity: float | None = Field(
        default=None,
        description="最大処理熱量（互換）",
        json_schema_extra=field_extra(HEAT_RATE_W),
    )


class OccupantModel(BaseModel):
    """Temperature-dependent human heat source. Count includes fractional occupancy."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    room: str = Field(min_length=1)
    count: float | list[float]
    total_W: float = Field(106., ge=0)
    sensible_W: float = Field(62., ge=0)
    reference_C: float = 24.
    slope_W_K: float = Field(3.6, ge=0)
    radiation: float = Field(.5, ge=0, le=1)

    @model_validator(mode="after")
    def check_model(self):
        counts = self.count if isinstance(self.count, list) else [self.count]
        if not counts or min(counts) < 0 or self.sensible_W > self.total_W:
            raise ValueError("Invalid occupancy or sensible heat outside total")
        return self


class HeatSourceModel(_StrictExtraBase):
    key: str | None = Field(default=None, description="ログ用識別名")
    room: str = Field(description="対象室ノード（nodes[].key）")
    generation_rate: ScalarOrSeries = Field(
        description="発熱量（顕熱）",
        json_schema_extra=field_extra(HEAT_RATE_W),
    )
    convection: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="対流成分比。未指定かつ radiation 未指定なら 1",
    )
    radiation: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="放射成分比。未指定かつ convection 未指定なら 0",
    )

    @model_validator(mode="after")
    def _fractions(self) -> "HeatSourceModel":
        if self.convection is not None and self.radiation is not None:
            if (self.convection + self.radiation) > 1.0 + 1e-9:
                raise ValueError("heat_source.convection + radiation は 1 以下である必要があります")
        return self


class HumiditySourceModel(_StrictExtraBase):
    key: str | None = Field(default=None, description="ログ用識別名")
    room: str | None = Field(default=None, description="対象室ノード（推奨キー）")
    target_node: str | None = Field(default=None, description="対象室（room の別名）")
    generation_rate: ScalarOrSeries | None = Field(
        default=None,
        description="発湿量",
        json_schema_extra=field_extra(MOISTURE_GEN_KG_S),
    )
    set: str | None = Field(default=None, description="対象室（旧形式）")
    mx: ScalarOrSeries | None = Field(
        default=None,
        description="発湿量（旧形式）",
        json_schema_extra=field_extra(MOISTURE_GEN_KG_S),
    )

    @model_validator(mode="after")
    def _require_target_and_rate(self) -> "HumiditySourceModel":
        room = self.room or self.target_node or self.set
        generation_rate = self.generation_rate if self.generation_rate is not None else self.mx
        if generation_rate is not None and room:
            if room != self.room or generation_rate != self.generation_rate:
                return self.model_copy(update={"room": room, "generation_rate": generation_rate})
            return self
        raise ValueError(
            "humidity_source には room（または target_node）と generation_rate、"
            "あるいは旧形式の set と mx が必要です"
        )


class AirconModel(_UnitTiming):
    key: str = Field(description="空調機名（必須）。展開後の空調ノード名")
    set: str | None = Field(default=None, description="温度制御対象ノード（必須、nodes[].key）")
    outside: str | None = Field(default=None, description="外気状態の参照ノード（必須、nodes[].key）")
    heating_setpoint: float | None = Field(
        default=None, description="AUTO 暖房設定温度（冷房設定と対で指定）", json_schema_extra=field_extra(TEMPERATURE_C),
    )
    cooling_setpoint: float | None = Field(
        default=None, description="AUTO 冷房設定温度（暖房設定より高い値）", json_schema_extra=field_extra(TEMPERATURE_C),
    )
    pre_temp: ScalarOrSeries | None = Field(
        default=None,
        description="要求設定温度。暖房・冷房の両設定を指定する場合を除き必須",
        json_schema_extra=field_extra(TEMPERATURE_C),
    )
    control_mode: Literal[
        "temperature_priority", "humidity_priority", "temperature_humidity", "ideal_room_load"
    ] = Field(default="temperature_priority", description="室温・室湿度の制御方式。temperature_priority（既定）/ humidity_priority / temperature_humidity / ideal_room_load")
    max_overcooling: float | None = Field(default=None, ge=0.0, allow_inf_nan=False, description="湿度優先時の許容過冷却幅 [K]（有限の非負値）。省略時 2.0。temperature_humidity では使わない")
    min_coil_temperature: float = Field(default=5.0, ge=0.0, le=20.0, description="冷却コイルの最低温度 [℃]。BF・Ao/Afでは温度優先にも適用")
    reheat_cop: float = Field(default=1.0, gt=0.0, description="温湿度満足時の再熱COP（既定は電気ヒーター）")
    pre_rh: ScalarOrSeries | None = Field(
        default=None,
        description="室RHの評価・制御目標（%）。温度優先では未達評価のみ、湿度優先・温湿度満足・ideal_room_loadでは冷房時必須",
        json_schema_extra=field_extra("%"),
    )
    mode: ScalarOrSeries | None = Field(default=None, description="運転モード。OFF / HEATING / COOLING / AUTO の定数または時系列")
    model: str | None = Field(
        default=None,
        description="CRIEPI / RAC / DUCT_CENTRAL / LATENT_EVALUATE。未指定時 RAC",
    )
    ac_spec: AcSpecModel | None = Field(default=None, description="機器性能（Q, P, P_fan, V_inner, V_outer 等）")
    vol: ScalarOrSeries | None = Field(
        default=None,
        description="固定風量の初期値。PQ 指定時はファン枝へ書かれない",
        json_schema_extra=field_extra(VOLUME_FLOW_M3_S),
    )
    vol_zero: float | None = Field(
        default=None,
        description="停止・熱処理負荷0時の循環風量（DUCT_CENTRAL）。未指定は0。送風時はファン電力を計上",
        json_schema_extra=field_extra(VOLUME_FLOW_M3_S),
    )
    p_max: float | None = Field(
        default=None,
        description="ファン PQ の最大静圧。p_max・p1・q1・q_max の4点を一組で指定すると PQ 方式",
        json_schema_extra=field_extra(PRESSURE_PA),
    )
    p1: float | None = Field(default=None, description="ファン PQ の中間点の静圧 [Pa]。4点を一組で指定")
    q1: float | None = Field(default=None, description="ファン PQ の中間点の風量 [m³/s]。4点を一組で指定")
    q_max: float | None = Field(default=None, description="ファン PQ の最大風量 [m³/s]。4点を一組で指定")
    area: float | None = Field(
        default=None,
        description="PQ 時の空調→吹出つなぎの断面積。既定0.05",
        json_schema_extra=field_extra(AREA_M2),
    )
    k_total: float | None = Field(default=None, description="PQ 時の空調→吹出つなぎの圧損係数。既定1")
    in_: str | None = Field(description="吸込ノード。省略時は set", default=None, alias="in")
    out: str | None = Field(default=None, description="吹出ノード。省略時は set")


class HeatRecoveryFanModel(_StrictExtraBase):
    p_max: float | None = None
    p1: float | None = None
    q1: float | None = None
    q_max: float | None = None


class HeatRecoveryVentModel(_StrictExtraBase):
    key: str
    outdoor: str | None = None
    room: str | None = None
    set: str | None = None
    oa: str | None = None
    sa: str | None = None
    ra: str | None = None
    ea: str | None = None
    in_: str | None = Field(default=None, alias="in")
    out: str | None = None
    return_: str | None = Field(default=None, alias="return")
    exhaust_out: str | None = None
    recovery: str | None = None
    model: str | None = None
    eta_t: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    eta_x: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    vol: float | None = None
    area: float | None = None
    k_total: float | None = None
    supply: HeatRecoveryFanModel | None = None
    exhaust: HeatRecoveryFanModel | None = None


class BuilderOptions(_WallInput):
    surface_layer_method: str | None = Field(default=None, description="全 surfaces の既定の壁モデル。rc のみ（既定）。response は廃止で入力エラー")
    add_surface: bool | None = Field(default=None, description="surfaces を展開する。既定 true")
    add_aircon: bool | None = Field(default=None, description="aircon を展開する。既定 true")
    add_heat_recovery_vent: bool | None = Field(default=None, description="heat_recovery_vent を展開する。既定 true")
    add_capacity: bool | None = Field(default=None, description="nodes[].thermal_mass から容量ノード・容量枝を作る。既定 true")
    add_moisture_capacity: bool | None = Field(default=None, description="nodes[].moisture_capacity から材料湿気容量ノード key_mx を作る。false では moisture_capacity を除き展開しない。既定 true")
    add_surface_solar: bool | None = Field(default=None, description="surfaces の日射を処理する（add_surface=true のとき）。既定 true")
    add_surface_nocturnal: bool | None = Field(default=None, description="surfaces の夜間放射を処理する（add_surface=true のとき）。既定 true")
    add_surface_radiation: bool | None = Field(default=None, description="室内長波放射の枝を作る（add_surface=true のとき）。対象は key の左側に現れるノード。既定 true")
    add_surface_radiation_exclude_glass: bool | None = Field(default=None, description="室内長波放射から part=glass を除く。既定 false")


class RawSimConfig(_WallInput):
    """API / builder が受け取る raw_config。"""

    simulation: SimulationSection = Field(description="計算期間・許容値・反復・連成（必須）")
    nodes: list[NodeModel] = Field(description="室・外気などのノード定義（必須）")

    @model_validator(mode="after")
    def _validate_aircon_contract(self) -> "RawSimConfig":
        from app.aircon_validation import validate_aircon_spec
        for node in self.nodes:
            if node.type == "aircon":
                validate_duration_seconds(node, self.simulation.index.timestep)
                validate_aircon_spec(node.model_dump(exclude_none=True))
        for ac in self.aircon or []:
            validate_duration_seconds(ac, self.simulation.index.timestep)
            validate_aircon_spec(ac.model_dump(exclude_none=True))
        return self
    ventilation_branches: list[VentilationBranchModel] = Field(description="換気ブランチ定義（空可）", default_factory=list)
    thermal_branches: list[ThermalBranchModel] = Field(description="熱ブランチ定義（空可）", default_factory=list)
    builder: BuilderOptions | None = Field(default=None, description="builder オプション")
    surfaces: list[SurfaceModel] | None = Field(default=None, description="壁・床・天井・ガラス等。builder が層ノードと熱枝へ展開")
    aircon: list[AirconModel] | None = Field(default=None, description="空調設定。builder が空調ノードと吸込・吹出枝へ展開")
    heat_recovery_vent: list[HeatRecoveryVentModel] | None = Field(default=None, description="熱交換換気。builder が4ポートの枝へ展開")
    occupants: list[OccupantModel] | None = None
    heat_source: list[HeatSourceModel] | None = Field(default=None, description="発熱（人体・機器等の顕熱）。builder が thermal_branches の heat_generation に変換。heat_sources も可")
    humidity_source: list[HumiditySourceModel] | None = Field(default=None, description="発湿源。builder が ventilation_branches の humidity_generation に変換。humidity_sources も可")
    series: dict[str, list[Any]] | None = Field(
        default=None,
        description='名前を付けて共有する時系列。時系列を書ける場所に `{"$series": "名前"}` と書くと、その配列に置き換える',
    )
    # 互換トップレベル builder オプション
    surface_layer_method: str | None = None
    add_surface: bool | None = None
    add_aircon: bool | None = None
    add_heat_recovery_vent: bool | None = None
    add_capacity: bool | None = None
    add_moisture_capacity: bool | None = None
    add_surface_solar: bool | None = None
    add_surface_nocturnal: bool | None = None
    add_surface_radiation: bool | None = None
    add_surface_radiation_exclude_glass: bool | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_source_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(resolve_series_refs(data))
        if "heat_source" not in data and "heat_sources" in data:
            data["heat_source"] = data.pop("heat_sources")
        else:
            data.pop("heat_sources", None)
        if "humidity_source" not in data and "humidity_sources" in data:
            data["humidity_source"] = data.pop("humidity_sources")
        else:
            data.pop("humidity_sources", None)

        hs = data.get("humidity_source")
        if isinstance(hs, dict):
            converted: list[dict[str, Any]] = []
            for key, item in hs.items():
                if not isinstance(item, dict):
                    converted.append({"key": str(key)})
                    continue
                row = {"key": str(key), **item}
                if row.get("room") is None and row.get("set"):
                    row["room"] = row["set"]
                if row.get("generation_rate") is None and "mx" in row:
                    row["generation_rate"] = row["mx"]
                converted.append(row)
            data["humidity_source"] = converted
        return data


class UnknownFieldError(ValueError):
    """未知キーを error モードで拒否したとき（HTTP 422 向け）。"""

    def __init__(self, message: str, *, details: list[dict[str, Any]] | None = None) -> None:
        super().__init__(message)
        self.details = details or []


def format_field_path(parts: Sequence[Any]) -> str:
    """['heat_source', 0, 'foo'] を heat_source[0].foo にする。"""
    out = ""
    for part in parts:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            token = str(part)
            out = f"{out}.{token}" if out else token
    return out or "config"


def _is_model_list(value: Any) -> TypeGuard[list[BaseModel]]:
    """モデルの配列か。時系列の数値を1要素ずつ調べないよう、先頭の要素で判定する。"""
    return isinstance(value, list) and bool(value) and isinstance(value[0], BaseModel)


def collect_unknown_fields(model: BaseModel, *, path: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    """Pydantic model_extra を再帰走査して未知キー一覧を返す。"""
    found: list[dict[str, Any]] = []
    extras = getattr(model, "__pydantic_extra__", None) or {}
    for key in extras:
        found.append({"path": list(path), "field": str(key)})

    for name in type(model).model_fields:
        value = getattr(model, name, None)
        child = path + (name,)
        if isinstance(value, BaseModel):
            found.extend(collect_unknown_fields(value, path=child))
        elif _is_model_list(value):
            for i, item in enumerate(value):
                found.extend(collect_unknown_fields(item, path=child + (i,)))
    return found


def dump_config_without_extras(model: BaseModel) -> Any:
    """model_extra を含めず builder 向け dict を作る。"""
    if isinstance(model, list):  # pragma: no cover
        return [dump_config_without_extras(x) if isinstance(x, BaseModel) else x for x in model]

    out: dict[str, Any] = {}
    for name, finfo in type(model).model_fields.items():
        key = finfo.alias or name
        # friction_factor は alias が二重定義されうるので、serialization_alias を優先
        ser_alias = getattr(finfo, "serialization_alias", None)
        if ser_alias:
            key = ser_alias
        val = getattr(model, name)
        if val is None:
            # 未設定の Optional は省略（builder 互換）
            if name not in model.model_fields_set:
                continue
            # 明示的 null も省略
            continue
        if isinstance(val, BaseModel):
            out[key] = dump_config_without_extras(val)
        elif _is_model_list(val):
            out[key] = [dump_config_without_extras(item) for item in val]
        elif isinstance(val, list):
            out[key] = list(val)
        else:
            out[key] = val
    return out


def _normalize_aliases(data: dict[str, Any]) -> None:
    """dump 後の alias フィールドを builder が期待するキーへ寄せる。"""
    vents = data.get("ventilation_branches")
    if isinstance(vents, list):
        for branch in vents:
            if not isinstance(branch, dict):
                continue
            if "lambda" in branch and "friction_factor" not in branch:
                branch["friction_factor"] = branch.pop("lambda")
            elif "lambda" in branch:
                branch.pop("lambda", None)

    surfaces = data.get("surfaces")
    if isinstance(surfaces, list):
        for surface in surfaces:
            if not isinstance(surface, dict):
                continue
            layers = surface.get("layers")
            if not isinstance(layers, list):
                continue
            for layer in layers:
                if isinstance(layer, dict) and "lambda_" in layer:
                    # should not happen if alias dump works; keep safe
                    layer.setdefault("lambda", layer.pop("lambda_"))


def prepare_raw_config(
    config: Union[RawSimConfig, dict[str, Any]],
    *,
    unknown_keys: UnknownKeysMode = "strip",
) -> tuple[dict[str, Any], list[str], list[dict[str, Any]]]:
    """
    RawSimConfig / dict を builder 向け dict に変換する。
    unknown_keys=strip: extras を落とし warning を返す
    unknown_keys=error: extras があれば UnknownFieldError
    """
    if isinstance(config, dict):
        model = RawSimConfig.model_validate(config)
    else:
        model = config

    unknowns = collect_unknown_fields(model)
    if unknowns and unknown_keys == "error":
        details = [
            {
                "type": "unknown_field",
                "loc": ["config", *u["path"], u["field"]],
                "msg": (
                    f"{format_field_path(u['path'])} に未定義のフィールド "
                    f"'{u['field']}' があります"
                ),
                "input": u["field"],
            }
            for u in unknowns
        ]
        raise UnknownFieldError(
            "unknown fields in config",
            details=details,
        )

    warnings: list[str] = []
    warning_details: list[dict[str, Any]] = []
    for u in unknowns:
        ctx = format_field_path(u["path"])
        msg = f"{ctx} に未定義のフィールド '{u['field']}' が指定されました。無視しました。"
        warnings.append(msg)
        warning_details.append(
            {
                "code": "unknown_field_stripped",
                "message": msg,
                "context": ctx,
                "field": u["field"],
                "path": list(u["path"]) + [u["field"]],
                "severity": "warning",
            }
        )

    data = dump_config_without_extras(model)
    assert isinstance(data, dict)
    _normalize_aliases(data)
    return data, warnings, warning_details


__all__ = [
    "AcSpecModel",
    "AirconModel",
    "BuilderOptions",
    "HeatSourceModel",
    "HumiditySourceModel",
    "NodeModel",
    "RawSimConfig",
    "SimulationCalcFlag",
    "SimulationIndex",
    "SimulationLog",
    "SimulationSection",
    "SimulationTolerance",
    "SurfaceModel",
    "ThermalBranchModel",
    "UnknownFieldError",
    "UnknownKeysMode",
    "VentilationBranchModel",
    "collect_unknown_fields",
    "dump_config_without_extras",
    "format_field_path",
    "prepare_raw_config",
]
