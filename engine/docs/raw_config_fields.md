# raw_config 項目一覧（自動生成）

> **自動生成** — `python scripts/gen_raw_config_reference.py` が `engine/app/schemas/config.py` の Pydantic スキーマから作ります。この表を手で直さず、スキーマの `Field(description=...)` を直して再生成してください。CI は差分があると失敗します。

項目の意味と組み立て順は [入力JSONの組み立て](../../docs/ai_input_guide.md)、builder の展開規則は [builder_json.md](builder_json.md) です。既定は空欄なら「未指定」（builder・solver 側の既定は説明欄）。時系列可の項目は、定数か長さ `simulation.index.length`（または1）の配列です。

未知キーは `/validate` の `unknown_keys=error` で拒否されます。

<a id="rawsimconfig"></a>

## トップレベル

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `simulation` | [simulation](#simulationsection) | ✓ |  |  |  | 計算期間・許容値・反復・連成（必須） |
| `nodes` | [nodes[]](#nodemodel)[] | ✓ |  |  |  | 室・外気などのノード定義（必須） |
| `ventilation_branches` | [ventilation_branches[]](#ventilationbranchmodel)[] |  |  |  |  | 換気ブランチ定義（空可） |
| `thermal_branches` | [thermal_branches[]](#thermalbranchmodel)[] |  |  |  |  | 熱ブランチ定義（空可） |
| `builder` | [builder](#builderoptions) |  |  |  |  | builder オプション |
| `surfaces` | [surfaces[]](#surfacemodel)[] |  |  |  |  | 壁・床・天井・ガラス等。builder が層ノードと熱枝へ展開 |
| `aircon` | [aircon[]](#airconmodel)[] |  |  |  |  | 空調設定。builder が空調ノードと吸込・吹出枝へ展開 |
| `heat_recovery_vent` | [heat_recovery_vent[]](#heatrecoveryventmodel)[] |  |  |  |  | 熱交換換気。builder が4ポートの枝へ展開 |
| `occupants` | [OccupantModel](#occupantmodel)[] |  |  |  |  |  |
| `heat_source` | [heat_source[]](#heatsourcemodel)[] |  |  |  |  | 発熱（人体・機器等の顕熱）。builder が thermal_branches の heat_generation に変換。heat_sources も可 |
| `humidity_source` | [humidity_source[]](#humiditysourcemodel)[] |  |  |  |  | 発湿源。builder が ventilation_branches の humidity_generation に変換。humidity_sources も可 |
| `series` | object |  |  |  |  | 名前を付けて共有する時系列。時系列を書ける場所に `{"$series": "名前"}` と書くと、その配列に置き換える |

互換のため、[builder](#builderoptions) の各キー（`surface_layer_method`, `add_surface`, `add_aircon`, `add_heat_recovery_vent`, `add_capacity`, `add_moisture_capacity`, `add_surface_solar`, `add_surface_nocturnal`, `add_surface_radiation`, `add_surface_radiation_exclude_glass`）はトップレベルにも書けます。

<a id="simulationsection"></a>

## simulation

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `index` | [simulation.index](#simulationindex) | ✓ |  |  |  | 計算期間と時間刻み |
| `tolerance` | [simulation.tolerance](#simulationtolerance) |  |  |  |  | 収束・合否の許容値 |
| `calc_flag` | [simulation.calc_flag](#simulationcalcflag) |  |  |  |  | 計算対象の全体フラグ。builder が自動設定するため入力では省略可 |
| `log` | [simulation.log](#simulationlog) |  |  |  |  | ログ設定 |
| `iteration` | [simulation.iteration](#simulationiteration) |  |  |  |  | 反復上限 |
| `coupling` | [simulation.coupling](#simulationcoupling) |  |  |  |  | 連成の設定 |
| `control` | [SimulationControl](#simulationcontrol) |  |  |  |  | 空調 ON/OFF の最小継続時間と制御間引き（既定はすべて無効） |
| `thermal_solver` | `"direct"` / `"condensed"` |  |  |  |  | 熱の解法。省略時は空調機の有無によらず温度未知数が768以上で壁体層が90%以上なら condensed、それ以外は direct。明示指定を優先 |
| `warmup` | [simulation.warmup](#simulationwarmup) |  |  |  |  | 助走。文字列 'MM-DD' は start の短縮形 |
| `max_inner_iteration` | integer |  |  | > 0 |  | 旧形式。iteration があれば max_inner は iteration を優先 |
| `max_coupling_iteration` | integer |  |  | > 0 |  | 旧形式。iteration の同名値より後に読まれ上書きする |
| `max_aircon_control_iteration` | integer |  |  | > 0 |  | 旧形式。iteration の同名値より後に読まれ上書きする |
| `output_selection` | object |  |  |  |  | 出力系列名と全列指定（true）または節点・枝などのキー配列。省略時は全出力。 |
| `wind_pressure_nodes` | string[] |  |  |  |  | 風圧継続の対象とする固定圧ノード。未指定なら行き止まり除去前の calc_p=false 全ノード、空配列で無効空配列で風圧継続を無効化する。 |
| `concentration_basis` | `"per_volume"` / `"mixing_ratio"` |  |  |  |  | 濃度の基準。per_volume（既定）は実体積あたり、mixing_ratio は ppm 等の乾き空気基準混合比 |
| `ventilation_balance` | `"volume"` / `"mass"` |  |  |  |  | 換気の圧力収支と熱・湿気の移流。キー省略は mass（質量流量収支・移流 ρ(T_風上)·Q）。volume は互換用の体積流量収支・移流 ρ0·Q（指定風量は ρ0·vol）（#155） |
| `ventilation_density` | `"dry"` / `"moist"` |  |  |  |  | dry（既定）または moist（湿り空気の浮力・乾き空気質量収支）。moist は質量収支・風上密度のみ |
| `ventilation_opening_density` | `"upwind"` / `"rho0"` |  |  |  |  | ventilation_balance=mass のときだけ指定可。開口・圧損の係数の密度。upwind（既定）は風上 ρ(T)、rho0 は 1.2 kg/m³ |

<a id="nodemodel"></a>

## nodes[]

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `min_on_timesteps` | integer |  |  | ≥ 0, ≤ 2147483647 |  | この機器の最小 ON 継続 [timesteps]。未指定なら simulation.control を継承 |
| `min_off_timesteps` | integer |  |  | ≥ 0, ≤ 2147483647 |  | この機器の最小 OFF 継続 [timesteps] |
| `min_on_seconds` | number |  |  | ≥ 0 | s | 最小 ON 継続 [s]。min_on_timesteps と併用不可 |
| `min_off_seconds` | number |  |  | ≥ 0 | s | 最小 OFF 継続 [s] |
| `key` | string | ✓ |  |  |  | ノード名（必須、void は禁止）。\|\| でコメント、&& で複合キー |
| `type` | string |  |  |  |  | ノードタイプ。例: normal, layer, capacity, aircon。raw では省略可（builder が normal を補完） |
| `subtype` | string |  |  |  |  | サブタイプ。例: surface, internal |
| `comment` | string |  |  |  |  | コメント |
| `t` | 時系列可 |  |  |  | degC | 温度。初期値または時系列。熱・換気枝に接続し未指定なら20 |
| `p` | 時系列可 |  |  |  | Pa | 圧力。初期値または時系列。換気枝に接続し未指定なら0 |
| `x` | 時系列可 |  |  |  | kg/kg' | 絶対湿度。calc_x=false では時系列の境界値、calc_x=true では初期値（一定の配列は初期値に畳み、変化する配列は拒否） |
| `c` | 時系列可 |  |  |  | - | 濃度。calc_c=false では時系列の境界値、calc_c=true では初期値（一定の配列は初期値に畳み、変化する配列は拒否） |
| `calc_t` | bool |  |  |  |  | 温度を未知数として解く |
| `calc_p` | bool |  |  |  |  | 圧力を未知数として解く |
| `calc_x` | bool |  |  |  |  | 絶対湿度を未知数として解く。空調ノードは false（吹出湿度の境界） |
| `calc_c` | bool |  |  |  |  | 濃度を未知数として解く。true のノードだけが concentration_c の出力対象 |
| `v` | number |  |  | ≥ 0 | m3 | 気積。湿気・濃度有効時に未指定なら0。v だけでは熱容量枝は生成されない |
| `beta` | 時系列可 |  |  |  | 1/s | 沈着・一次減衰率。calc_flag.c=true かつ calc_c=true のノードで使用 |
| `thermal_mass` | number |  |  |  | J/K | builder が容量ノード・容量枝へ展開する総熱容量（空気分を含めて指定） |
| `moisture_capacity` | number |  |  |  |  | builder が材料側の追加節点へ展開する付加湿気容量。単位は moisture_capacity_unit |
| `moisture_time_constant_s` | number |  |  | > 0 |  | 空気湿度固定時の材料応答時定数 [s]。省略時は計算刻み |
| `moisture_capacity_unit` | string |  |  |  |  | 湿気容量の入力単位。"J/(kg/kg')"（既定）または "kg/(kg/kg)" |
| `w` | 時系列可 |  |  |  |  | 材料状態。calc_x=true では初期値（一定の配列は初期値に畳み、変化する配列は拒否）。湿気求解後は current_x に追従 |
| `ref_node` | string |  |  |  |  | 参照ノード（nodes[].key） |
| `in_node` | string |  |  |  |  | solver 形式の空調ノード: 吸込ノード |
| `set_node` | string |  |  |  |  | solver 形式の空調ノード: 温度制御対象ノード |
| `outside_node` | string |  |  |  |  | solver 形式の空調ノード: 外気状態の参照ノード |
| `heating_setpoint` | number |  |  |  | degC | AUTO 暖房設定温度（冷房設定と対で指定） |
| `cooling_setpoint` | number |  |  |  | degC | AUTO 冷房設定温度（暖房設定より高い値） |
| `pre_temp` | 時系列可 |  |  |  | degC | 空調の要求設定温度。type=aircon で暖房・冷房の両設定を指定する場合を除き必須 |
| `control_mode` | `"temperature_priority"` / `"humidity_priority"` / `"temperature_humidity"` / `"ideal_room_load"` |  | `"temperature_priority"` |  |  | 室温・室湿度の制御方式。temperature_priority（既定）/ humidity_priority / temperature_humidity / ideal_room_load |
| `max_overcooling` | number |  |  | ≥ 0.0 |  | 湿度優先時の許容過冷却幅 [K]（有限の非負値）。省略時 2.0。temperature_humidity では使わない |
| `min_coil_temperature` | number |  | `5.0` | ≥ 0.0, ≤ 20.0 |  | 冷却コイルの最低温度 [℃]。BF・Ao/Afでは温度優先にも適用 |
| `reheat_cop` | number |  | `1.0` | > 0.0 |  | 温湿度満足時の再熱COP（既定は電気ヒーター） |
| `pre_rh` | 時系列可 |  |  |  | % | 室RHの評価・制御目標（%）。温度優先では未達評価のみ、湿度優先・温湿度満足・ideal_room_loadでは冷房時必須 |
| `model` | string |  |  |  |  | 空調の能力・COP モデル。CRIEPI / RAC / DUCT_CENTRAL / LATENT_EVALUATE。未指定時 RAC |
| `mode` | 時系列可 |  |  |  |  | 空調の運転モード。OFF / HEATING / COOLING / AUTO の定数または時系列 |
| `ac_spec` | [ac_spec](#acspecmodel) |  |  |  |  | 空調の機器性能 |
| `vol_zero` | number |  |  |  | m3/s | 停止・熱処理負荷0時の循環風量（DUCT_CENTRAL）。未指定は0。送風時はファン電力を計上 |

<a id="ventilationbranchmodel"></a>

## ventilation_branches[]

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `key` | string | ✓ |  |  |  | ブランチ名（必須）。A->B->C でチェーン展開 |
| `type` | string |  |  |  |  | ブランチタイプ。simple_opening / gap / fan / fixed_flow / pressure_loss |
| `subtype` | string |  |  |  |  | サブタイプ |
| `comment` | string |  |  |  |  | コメント |
| `source` | string |  |  |  |  | ソースノード（nodes[].key）。流量は source→target を正とする |
| `target` | string |  |  |  |  | ターゲットノード（nodes[].key） |
| `enable` | bool \| bool[] |  |  |  |  | 有効フラグ（定数または時系列） |
| `h_from` | number |  |  |  | m | 出発点高さ（各ノードの圧力基準面から。基準面を統一する） |
| `h_to` | number |  |  |  | m | 到達点高さ（各ノードの圧力基準面から。基準面を統一する） |
| `eta` | number |  |  | ≥ 0, ≤ 1 |  | 除塵効率 [-]。0 以上 1 以下 |
| `alpha` | number |  |  |  | - | 流量係数（simple_opening） |
| `area` | number |  |  |  | m2 | 開口面積（simple_opening、pressure_loss） |
| `a` | number |  |  |  |  | 隙間の流量係数 [m³/(s·Pa^(1/n))]（gap）。開口率ではない |
| `n` | number |  |  |  |  | 隙間の指数（gap。式では逆数を使用） |
| `p_max` | number |  |  |  | Pa | 最大静圧 |
| `q_max` | number |  |  |  |  | 最大風量 [m³/s]（fan） |
| `p1` | number |  |  |  |  | PQ の中間点の静圧 [Pa]（fan） |
| `q1` | number |  |  |  |  | PQ の中間点の風量 [m³/s]（fan） |
| `vol` | 時系列可 |  |  |  | m3/s | 固定風量（fixed_flow）。builder も換算しない。例: 30 m³/h → 30/3600 |
| `k_total` | number |  |  |  |  | 合成圧損係数（pressure_loss） |
| `friction_factor` | number |  |  |  |  | 摩擦係数 λ（pressure_loss） |
| `lambda` | number |  |  |  |  | friction_factor の別名（pressure_loss） |
| `length` | number |  |  |  | m | 要素長（pressure_loss） |
| `diameter` | number |  |  |  | m | 水力直径（pressure_loss） |
| `zeta_total` | number |  |  |  |  | 局所損失係数の合計（pressure_loss、任意） |
| `humidity_generation` | 時系列可 |  |  |  | kg/s | target への発湿源 |
| `humidity_source_type` | `"vapor_injection"` / `"room_evaporation"` / `"external_source"` |  |  |  |  | 発湿の分類（湿りエンタルピー方式で発湿熱に反映）。vapor_injection / room_evaporation / external_source。未指定はソルバ既定 vapor_injection |
| `dust_generation` | 時系列可 |  |  |  |  | target への発塵源（濃度単位に合わせる） |

<a id="thermalbranchmodel"></a>

## thermal_branches[]

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `key` | string | ✓ |  |  |  | ブランチ名（必須） |
| `type` | string |  |  |  |  | ブランチタイプ。例: conductance, heat_generation |
| `subtype` | string |  |  |  |  | サブタイプ。例: convection, conduction, radiation, solar_gain |
| `comment` | string |  |  |  |  | コメント |
| `source` | string |  |  |  |  | ソースノード（nodes[].key） |
| `target` | string |  |  |  |  | ターゲットノード（nodes[].key） |
| `enable` | bool \| bool[] |  |  |  |  | 有効フラグ（定数または時系列） |
| `conductance` | number |  |  | ≥ 0 | W/K | 熱コンダクタンス |
| `u_value` | number |  |  |  | W/(m2·K) | 面積当たり熱コンダクタンス。conductance = u_value * area |
| `area` | number |  |  |  | m2 | 面積 |
| `heat_generation` | 時系列可 |  |  |  | W | target への発熱源 |
| `moisture_conductance` | number |  |  |  |  | 湿気コンダクタンス |
| `moisture_transfer_type` | `"phase_change"` / `"vapor_diffusion"` / `"liquid_transport"` / `"sorption"` |  |  |  |  | 湿気移動種別。phase_change のみ潜熱診断対象。liquid_transport / sorption は将来用分類（現状は kΔx のみ）。 |

<a id="builderoptions"></a>

## builder

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `surface_layer_method` | string |  |  |  |  | 全 surfaces の既定の壁モデル。rc のみ（既定）。response は廃止で入力エラー |
| `add_surface` | bool |  |  |  |  | surfaces を展開する。既定 true |
| `add_aircon` | bool |  |  |  |  | aircon を展開する。既定 true |
| `add_heat_recovery_vent` | bool |  |  |  |  | heat_recovery_vent を展開する。既定 true |
| `add_capacity` | bool |  |  |  |  | nodes[].thermal_mass から容量ノード・容量枝を作る。既定 true |
| `add_moisture_capacity` | bool |  |  |  |  | nodes[].moisture_capacity から材料湿気容量ノード key_mx を作る。false では moisture_capacity を除き展開しない。既定 true |
| `add_surface_solar` | bool |  |  |  |  | surfaces の日射を処理する（add_surface=true のとき）。既定 true |
| `add_surface_nocturnal` | bool |  |  |  |  | surfaces の夜間放射を処理する（add_surface=true のとき）。既定 true |
| `add_surface_radiation` | bool |  |  |  |  | 室内長波放射の枝を作る（add_surface=true のとき）。対象は key の左側に現れるノード。既定 true |
| `add_surface_radiation_exclude_glass` | bool |  |  |  |  | 室内長波放射から part=glass を除く。既定 false |

<a id="surfacemodel"></a>

## surfaces[]

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `whole_window_u` | number |  |  | > 0 | W/(m2·K) | 窓全体の熱貫流率（両側の表面抵抗込み） |
| `key` | string | ✓ |  |  |  | 「室A->室B」の2端子（必須）。\|\| 以降はコメント。層は室A側から並べる |
| `part` | string |  |  |  |  | 室A側の部位（必須）。wall / floor / ceiling / glass（window は glass）。floor の反対側は ceiling |
| `area` | number |  |  |  | m2 | 面積 |
| `layers` | [surfaces[].layers[]](#surfacelayermodel)[] |  |  |  |  | 層構成（室A側→室B側）。省略時は u_value |
| `u_value` | number |  |  |  | W/(m2·K) | layers 省略時の表面間コンダクタンス/面積。表面抵抗を含む部位全体の熱貫流率ではない |
| `alpha_i` | number |  |  |  |  | 室A側の対流熱伝達率 [W/(m²·K)]。既定4.4（whole_window_u では 1/0.11） |
| `alpha_o` | number |  |  |  |  | 室B側の対流熱伝達率 [W/(m²·K)]。既定20.3（whole_window_u では 1/0.04） |
| `layer_method` | string |  |  |  |  | 壁モデル。rc。未指定は builder.surface_layer_method |
| `solar` | 時系列可 |  |  |  | W/m2 | 日射取得 |
| `nocturnal` | 時系列可 |  |  |  | W/m2 | 夜間放射（推奨キー） |
| `night_radiation` | 時系列可 |  |  |  | W/m2 | 夜間放射（互換キー） |
| `eta` | number |  |  |  |  | 日射吸収率（ガラスでは SCR 未指定時の値） |
| `epsilon` | number |  |  |  |  | 長波放射率 |
| `comment` | string |  |  |  |  | コメント |
| `a_capacity` | number |  |  |  |  | u_value の面の面積当たり熱容量 [J/(m²·K)]。両表面へ1/2ずつ。既定0 |
| `SCC` | number |  |  |  |  | 窓透過日射のうち室空気へ入る割合。既定0 |
| `SCR` | number |  |  |  |  | 窓透過日射のうち室内表面へ配る割合。既定は eta、無ければ0.8 |
| `scc` | number |  |  |  |  | SCC の別名 |
| `scr` | number |  |  |  |  | SCR の別名 |
| `scr_distribution` | `"simheat"` |  |  |  |  | 窓透過日射の SCR 室内配分の明示（省略時も同じ）。'simheat' のみ可。床50%/その他50%を面積×吸収率で按分し ΣQi=Qrad を保存。受熱面 eta で放射をさらに減衰させる旧配分は不可。 |

<a id="airconmodel"></a>

## aircon[]

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `min_on_timesteps` | integer |  |  | ≥ 0, ≤ 2147483647 |  | この機器の最小 ON 継続 [timesteps]。未指定なら simulation.control を継承 |
| `min_off_timesteps` | integer |  |  | ≥ 0, ≤ 2147483647 |  | この機器の最小 OFF 継続 [timesteps] |
| `min_on_seconds` | number |  |  | ≥ 0 | s | 最小 ON 継続 [s]。min_on_timesteps と併用不可 |
| `min_off_seconds` | number |  |  | ≥ 0 | s | 最小 OFF 継続 [s] |
| `key` | string | ✓ |  |  |  | 空調機名（必須）。展開後の空調ノード名 |
| `set` | string |  |  |  |  | 温度制御対象ノード（必須、nodes[].key） |
| `outside` | string |  |  |  |  | 外気状態の参照ノード（必須、nodes[].key） |
| `heating_setpoint` | number |  |  |  | degC | AUTO 暖房設定温度（冷房設定と対で指定） |
| `cooling_setpoint` | number |  |  |  | degC | AUTO 冷房設定温度（暖房設定より高い値） |
| `pre_temp` | 時系列可 |  |  |  | degC | 要求設定温度。暖房・冷房の両設定を指定する場合を除き必須 |
| `control_mode` | `"temperature_priority"` / `"humidity_priority"` / `"temperature_humidity"` / `"ideal_room_load"` |  | `"temperature_priority"` |  |  | 室温・室湿度の制御方式。temperature_priority（既定）/ humidity_priority / temperature_humidity / ideal_room_load |
| `max_overcooling` | number |  |  | ≥ 0.0 |  | 湿度優先時の許容過冷却幅 [K]（有限の非負値）。省略時 2.0。temperature_humidity では使わない |
| `min_coil_temperature` | number |  | `5.0` | ≥ 0.0, ≤ 20.0 |  | 冷却コイルの最低温度 [℃]。BF・Ao/Afでは温度優先にも適用 |
| `reheat_cop` | number |  | `1.0` | > 0.0 |  | 温湿度満足時の再熱COP（既定は電気ヒーター） |
| `pre_rh` | 時系列可 |  |  |  | % | 室RHの評価・制御目標（%）。温度優先では未達評価のみ、湿度優先・温湿度満足・ideal_room_loadでは冷房時必須 |
| `mode` | 時系列可 |  |  |  |  | 運転モード。OFF / HEATING / COOLING / AUTO の定数または時系列 |
| `model` | string |  |  |  |  | CRIEPI / RAC / DUCT_CENTRAL / LATENT_EVALUATE。未指定時 RAC |
| `ac_spec` | [ac_spec](#acspecmodel) |  |  |  |  | 機器性能（Q, P, P_fan, V_inner, V_outer 等） |
| `vol` | 時系列可 |  |  |  | m3/s | 固定風量の初期値。PQ 指定時はファン枝へ書かれない |
| `vol_zero` | number |  |  |  | m3/s | 停止・熱処理負荷0時の循環風量（DUCT_CENTRAL）。未指定は0。送風時はファン電力を計上 |
| `p_max` | number |  |  |  | Pa | ファン PQ の最大静圧。p_max・p1・q1・q_max の4点を一組で指定すると PQ 方式 |
| `p1` | number |  |  |  |  | ファン PQ の中間点の静圧 [Pa]。4点を一組で指定 |
| `q1` | number |  |  |  |  | ファン PQ の中間点の風量 [m³/s]。4点を一組で指定 |
| `q_max` | number |  |  |  |  | ファン PQ の最大風量 [m³/s]。4点を一組で指定 |
| `area` | number |  |  |  | m2 | PQ 時の空調→吹出つなぎの断面積。既定0.05 |
| `k_total` | number |  |  |  |  | PQ 時の空調→吹出つなぎの圧損係数。既定1 |
| `in` | string |  |  |  |  | 吸込ノード。省略時は set |
| `out` | string |  |  |  |  | 吹出ノード。省略時は set |

<a id="heatrecoveryventmodel"></a>

## heat_recovery_vent[]

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `key` | string | ✓ |  |  |  |  |
| `outdoor` | string |  |  |  |  |  |
| `room` | string |  |  |  |  |  |
| `set` | string |  |  |  |  |  |
| `oa` | string |  |  |  |  |  |
| `sa` | string |  |  |  |  |  |
| `ra` | string |  |  |  |  |  |
| `ea` | string |  |  |  |  |  |
| `in` | string |  |  |  |  |  |
| `out` | string |  |  |  |  |  |
| `return` | string |  |  |  |  |  |
| `exhaust_out` | string |  |  |  |  |  |
| `recovery` | string |  |  |  |  |  |
| `model` | string |  |  |  |  |  |
| `eta_t` | number |  |  | ≥ 0, ≤ 1 |  |  |
| `eta_x` | number |  |  | ≥ 0, ≤ 1 |  |  |
| `vol` | number |  |  |  |  |  |
| `area` | number |  |  |  |  |  |
| `k_total` | number |  |  |  |  |  |
| `supply` | [heat_recovery_vent[].supply / exhaust](#heatrecoveryfanmodel) |  |  |  |  |  |
| `exhaust` | [heat_recovery_vent[].supply / exhaust](#heatrecoveryfanmodel) |  |  |  |  |  |

<a id="occupantmodel"></a>

## OccupantModel

Temperature-dependent human heat source. Count includes fractional occupancy.

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `room` | string | ✓ |  |  |  |  |
| `count` | number \| number[] | ✓ |  |  |  |  |
| `total_W` | number |  | `106.0` | ≥ 0 |  |  |
| `sensible_W` | number |  | `62.0` | ≥ 0 |  |  |
| `reference_C` | number |  | `24.0` |  |  |  |
| `slope_W_K` | number |  | `3.6` | ≥ 0 |  |  |
| `radiation` | number |  | `0.5` | ≥ 0, ≤ 1 |  |  |

<a id="heatsourcemodel"></a>

## heat_source[]

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `key` | string |  |  |  |  | ログ用識別名 |
| `room` | string | ✓ |  |  |  | 対象室ノード（nodes[].key） |
| `generation_rate` | 時系列可 | ✓ |  |  | W | 発熱量（顕熱） |
| `convection` | number |  |  | ≥ 0, ≤ 1 |  | 対流成分比。未指定かつ radiation 未指定なら 1 |
| `radiation` | number |  |  | ≥ 0, ≤ 1 |  | 放射成分比。未指定かつ convection 未指定なら 0 |

<a id="humiditysourcemodel"></a>

## humidity_source[]

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `key` | string |  |  |  |  | ログ用識別名 |
| `room` | string |  |  |  |  | 対象室ノード（推奨キー） |
| `target_node` | string |  |  |  |  | 対象室（room の別名） |
| `generation_rate` | 時系列可 |  |  |  | kg/s | 発湿量 |
| `set` | string |  |  |  |  | 対象室（旧形式） |
| `mx` | 時系列可 |  |  |  | kg/s | 発湿量（旧形式） |

<a id="simulationindex"></a>

## simulation.index

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `start` | string | ✓ |  |  |  | シミュレーション開始時刻（ISO8601 等） |
| `end` | string | ✓ |  |  |  | シミュレーション終了時刻 |
| `timestep` | integer | ✓ |  | > 0, ≤ 2147483647 | s | 正の整数秒の時間刻み |
| `length` | integer | ✓ |  | > 0, ≤ 2147483647 |  | ステップ数 |

<a id="simulationtolerance"></a>

## simulation.tolerance

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `ventilation` | number |  |  |  | m3/s | 圧力/換気残差許容 [m³/s] |
| `thermal` | number |  |  |  |  | 互換の代表値。未指定の用途別キーへコピーする。従来どおり必須 |
| `convergence` | number |  |  |  |  | 連成反復の収束許容。coupling_* が未指定・0以下のときに使う |
| `aircon_temperature` | number |  |  |  |  | 空調 ON/OFF の温度差判定の許容 [K] |
| `aircon_restart_band` | number |  |  | ≥ 0 |  | 停止後の再起動ヒステリシス床 [K]。有限の非負値を明示すると全時間ステップで固定し、0で床なし。未指定時は通常暖房0.1、その他0.01 |
| `thermal_balance` | number |  |  |  | W | 1回の熱計算の熱収支 RMSE の合否許容 [W]。採用状態の受理は coupling_temperature による温度欠損で判定する |
| `thermal_linear_residual` | number |  |  |  |  | DirectT 線形残差の相対許容 max\|Ax-b\|/max(1,\|b\|) |
| `coupling_pressure` | number |  |  |  | Pa | 連成反復の圧力変化の停止判定 [Pa]。未指定・0以下は convergence |
| `coupling_temperature` | number |  |  |  |  | 連成反復の温度変化の停止判定 [K]。未指定・0以下は convergence |
| `coupling_humidity` | number |  |  |  |  | 連成反復の湿度変化の停止判定 [kg/kg]。未指定・0以下は convergence |

<a id="simulationcalcflag"></a>

## simulation.calc_flag

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `p` | bool |  |  |  |  | 圧力（換気）計算の全体 ON/OFF。builder が自動設定する |
| `t` | bool |  |  |  |  | 温度（熱）計算の全体 ON/OFF。builder が自動設定する |
| `x` | bool |  |  |  |  | 湿度計算の全体 ON/OFF。nodes[].calc_x と組み合わせる |
| `c` | bool |  |  |  |  | 濃度計算の全体 ON/OFF。nodes[].calc_c と組み合わせる |

<a id="simulationlog"></a>

## simulation.log

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `verbosity` | integer |  |  | ≥ 0, ≤ 3 |  | ログの詳細度。0 silent、1 normal（既定）、2 verbose、3 debug |

<a id="simulationiteration"></a>

## simulation.iteration

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `max_inner` | integer |  |  | > 0 |  | 内側連成の反復上限。既定100 |
| `max_coupling` | integer |  |  | > 0 |  | 連成反復の上限。既定は max_inner |
| `max_aircon_control` | integer |  |  | > 0 |  | 空調制御の外側反復の上限。既定は max_inner |

<a id="simulationcoupling"></a>

## simulation.coupling

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `moisture_enabled` | bool |  |  |  |  | 換気・熱・湿気の3回路網連成。既定 true |
| `humidity_relaxation` | number |  |  | > 0, ≤ 1 |  | 湿度の緩和係数。既定1.0 |
| `temperature_relaxation` | number |  |  | > 0, ≤ 1 |  | 温度 Picard 緩和の上限（振動時はさらに下げる）。既定1.0 |
| `latent_relaxation` | number |  |  | > 0, ≤ 1 |  | 潜熱フィードバックの緩和。既定0.5 |
| `latent_coupling_mode` | `0` / `2` \| `"disabled"` / `"Disabled"` / `"DISABLED"` / `"from_phase_change"` / `"FromPhaseChange"` |  |  |  |  | 潜熱→熱の連成。disabled（既定, 0）/ from_phase_change（2）。from_humidity_change（1）は廃止で入力エラー |
| `latent_absolute_tolerance_w` | number |  |  | ≥ 0 |  | 潜熱源の収束の絶対許容 [W]。\|ΔQ\| ≤ abs + rel·max(\|Q_old\|,\|Q_new\|)。既定1.0 |
| `latent_relative_tolerance` | number |  |  | ≥ 0 |  | 潜熱源の収束の相対許容。既定1e-3 |
| `moist_enthalpy_enabled` | bool |  |  |  |  | 換気移流・空気蓄熱・空調処理を湿り空気エンタルピーで解く。既定 false |
| `humidity_solver_max_iter` | integer |  |  | > 0 |  | 廃止予定。直接法のため無視する（警告） |
| `humidity_solver_tolerance` | number |  |  | > 0 |  | 湿気の直接法の残差許容。既定1e-9 |

<a id="simulationcontrol"></a>

## SimulationControl

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `min_on_timesteps` | integer |  |  | ≥ 0, ≤ 2147483647 |  | 空調の最小 ON 継続 [timesteps]。0 または未指定で無効 |
| `min_off_timesteps` | integer |  |  | ≥ 0, ≤ 2147483647 |  | 空調の最小 OFF 継続 [timesteps]。0 または未指定で無効 |
| `min_on_seconds` | number |  |  | ≥ 0 | s | 最小 ON 継続 [s]。timestep から step 数へ切り上げ。min_on_timesteps と併用不可 |
| `min_off_seconds` | number |  |  | ≥ 0 | s | 最小 OFF 継続 [s]。min_off_timesteps と併用不可 |
| `control_interval_timesteps` | integer |  |  | ≥ 0, ≤ 2147483647 |  | ON/OFF 制御の間引き [timesteps]。2 以上で index%%interval==0 のステップのみ再評価 |
| `control_interval_seconds` | number |  |  | ≥ 0 | s | 制御間引き [s]。control_interval_timesteps と併用不可 |

<a id="simulationwarmup"></a>

## simulation.warmup

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `start` | string | ✓ |  |  |  | 助走開始日（MM-DD）。典型年のこの日以降を先頭に付けてから解く |
| `steps` | integer |  |  | ≥ 1 |  | builder が埋める助走ステップ数 |
| `eval_start` | string |  |  |  |  | 評価開始時刻（助走適用前の index.start） |
| `eval_length` | integer |  |  | ≥ 1 |  | 評価期間のステップ数 |

<a id="acspecmodel"></a>

## ac_spec

空調機器仕様。カタログ値（Q/P/V_*）と制御用 min_process を分離する。 モデル種別ごとの必須キーは OpenAPI description と aircon_control.md を参照。

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `Q` | [ac_spec.Q / P / P_fan / V_inner / V_outer](#modecapacitymodel) |  |  |  |  | 能力 [kW] |
| `P` | [ac_spec.Q / P / P_fan / V_inner / V_outer](#modecapacitymodel) |  |  |  |  | 消費電力 [kW] |
| `P_fan` | [ac_spec.Q / P / P_fan / V_inner / V_outer](#modecapacitymodel) |  |  |  |  | ファン消費電力 [kW] |
| `V_inner` | [ac_spec.Q / P / P_fan / V_inner / V_outer](#modecapacitymodel) |  |  |  |  | 室内機風量 [m³/s] |
| `V_outer` | [ac_spec.Q / P / P_fan / V_inner / V_outer](#modecapacitymodel) |  |  |  |  | 室外機風量 [m³/s] |
| `min_process` | [ac_spec.min_process](#minprocessmodel) |  |  |  |  | 制御用最低処理能力 [kW]。カタログ Q.min とは独立 |
| `latent_method` | string |  |  |  |  | 潜熱処理方式: rh95 / bf / coil_aoaf / rh100（none同義）。湿度優先は各方式または ideal_coil（省略時）、温湿度満足は ideal_coil |
| `bf` | number |  |  |  |  | 潜熱BF法の基準風量でのバイパスファクター。全別名を省略した場合は0.1 |
| `BF` | number |  |  |  |  | bfの別名。明示値を優先し、省略時に0.1を使用 |
| `bypass_factor` | number |  |  |  |  | bfの別名。明示値を優先し、省略時に0.1を使用 |
| `bf_reference_flow_rate` | number |  |  |  | m3/s | BFの基準風量 [m³/s]。省略時はV_inner.cooling.rtd。両方なければ固定BF |
| `bf_flow_correction` | bool |  |  |  |  | 基準風量によるBF補正。省略時true。falseで従来の固定BF |
| `Af` | number |  |  |  | m2 | コイル前面面積（coil_aoaf）。既定0.133 |
| `coil_face_area` | number |  |  |  | m2 | Af の別名 |
| `Ao` | number |  |  |  | m2 | コイル有効表面積（coil_aoaf）。既定4.84 |
| `coil_surface_area` | number |  |  |  | m2 | Ao の別名 |
| `dualcompressor` | bool |  |  |  |  | 容量可変型の切り替え（RAC） |
| `max_heat_capacity` | number |  |  |  | W | 最大処理熱量（互換） |

<a id="surfacelayermodel"></a>

## surfaces[].layers[]

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `lambda` | number |  |  |  | W/(m·K) | 熱伝導率 |
| `t` | number |  |  |  | m | 層の実厚さ（m で指定。mm で入れると容量が約1000倍） |
| `v_capa` | number |  |  |  | J/(m3·K) | 容積比熱 |
| `air_layer` | bool |  |  |  |  | 中空層として展開（thermal_resistance と t>0 が必要） |
| `ventilated_air_layer` | bool |  |  |  |  | 通気層として展開（中心節点を追加）。air_layer と併用不可 |
| `thermal_resistance` | number |  |  |  | m2·K/W | 熱抵抗 |
| `r_value` | number |  |  |  |  | thermal_resistance の別名 |
| `r` | number |  |  |  |  | thermal_resistance の別名 |
| `air_v_capa` | number |  |  |  |  | 中空層・通気層の空気の体積熱容量 [J/(m³·K)]。既定1298 |
| `alpha_c1` | number |  |  |  |  | 通気層の左端–中心の対流熱伝達率 [W/(m²·K)]。既定4.4 |
| `alpha_c2` | number |  |  |  |  | 通気層の中心–右端の対流熱伝達率 [W/(m²·K)]。既定4.4 |
| `alpha_r` | number |  |  |  |  | 通気層の両端間の放射熱伝達率 [W/(m²·K)]。既定4.7 |

<a id="heatrecoveryfanmodel"></a>

## heat_recovery_vent[].supply / exhaust

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `p_max` | number |  |  |  |  |  |
| `p1` | number |  |  |  |  |  |
| `q1` | number |  |  |  |  |  |
| `q_max` | number |  |  |  |  |  |

<a id="modecapacitymodel"></a>

## ac_spec.Q / P / P_fan / V_inner / V_outer

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `cooling` | [ac_spec.<量>.cooling / heating](#capacityratingmodel) |  |  |  |  | 冷房 |
| `heating` | [ac_spec.<量>.cooling / heating](#capacityratingmodel) |  |  |  |  | 暖房 |

<a id="minprocessmodel"></a>

## ac_spec.min_process

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `heating` | number |  |  |  | kW | 制御用最低処理能力 |
| `cooling` | number |  |  |  | kW | 制御用最低処理能力 |

<a id="capacityratingmodel"></a>

## ac_spec.<量>.cooling / heating

min/mid/rtd/max/dsgn。Q/P では kW、V_inner/V_outer では m³/s。

| キー | 型 | 必須 | 既定 | 制約 | 単位 | 説明 |
|---|---|---|---|---|---|---|
| `min` | number |  |  |  |  | 最小（カタログ。性能同定用で、ON/OFF・風量床には使わない） |
| `mid` | number |  |  |  |  | 中間 |
| `rtd` | number |  |  |  |  | 定格 |
| `max` | number |  |  |  |  | 最大 |
| `dsgn` | number |  |  |  |  | 設計値（V_inner.dsgn は m³/s） |
