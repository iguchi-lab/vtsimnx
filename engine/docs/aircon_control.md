# 空調制御の実装契約

> **実装契約** — 判定条件・閾値・既定値の規範は [仕様 第十一章](../../docs/specification/11_equipment.md)、使い方・式・入力の意味は [空調のモデルと制御](../../docs/aircon.md)。この文書はそれらを関数・状態・ログに対応付けます。値を変えるときは仕様とコードを直します。ループ全体の位置は [simulation_loops.md](simulation_loops.md)、COP と送風機式は [acmodel_overview.md](acmodel_overview.md)。

solver の空調制御が、どのノード・枝を使い、1 タイムステップの中でいつ何を決め、どの量を固定してどれを解き直すかを定めます。後半（§10）はモデル別の `ac_spec` のキーです。

温度だけによる発停と負荷追従風量の説明は、温度優先および暖房に適用します。冷房の湿度優先・温湿度満足では、`CoolingRequest` が温度・除湿・再熱要求と過冷却制約をまとめ、`controlAllAircons` が発停に使います。DUCT_CENTRAL の風量は `aircon/aircon_operating_point.cpp` による有限候補の比較で選び、各候補の能力探索中に通常の風量則で上書きせず、最終候補も物理収支を検査します。温度要求で起動した湿度優先ダクトも、乾いた冷たい還気だけで制御可能か、同じ既存の送風・除湿試行で確認する。顕熱輸送の単一ダクトで湿度制御中の固定風量・実効設定が連成求解の適用条件を満たす場合、PT連成を試行できる。湿り空気輸送の候補や不適合な試行は既存の求解経路を維持する。各風量候補の開始値は設定範囲内に置き、能力制限状態は解いた結果からだけ判定します。固定風量候補の吹出湿度は既存の精密境界許容で照合し、再熱のない湿度優先冷房の逆方向コイルは候補受理で棄却します。候補の範囲・再熱・未達量は[使い方 §7](../../docs/aircon.md#7-湿度優先と温湿度満足)を参照してください。

---

## 1. ノードと枝

### 1.1 エアコンノード

builder で `aircon` を与えると、solver 形式では `type="aircon"` のノードと、送風を表す換気ブランチ（吸込空間 → 空調、空調 → 吹出先）が追加されます。

| 項目 | 意味 |
|---|---|
| `key` | エアコンノード名 |
| `in_node` | 還気側（実機の吸込空間） |
| `set_node` | 設定温度をかける対象室（吸込空間と異なってよい） |
| `outside_node` | 外気条件参照先 |
| `mode` | `OFF` / `HEATING` / `COOLING` / `AUTO` の時系列 |
| `pre_temp` | 設定温度の時系列（必須。省略はエラー。全時刻 20°C にはしない。OFF 時刻の NaN のみ 20°C） |
| `ac_spec` | 能力・消費電力・風量などの仕様（§10） |

同一 `set_node` を複数空調が制御する入力は `initializeModels()` で拒否します。

### 1.2 遠隔 set

**エアコンの吸込・吹出がある空間と、温度制御の対象空間を分離できます。** エアコン本体を階間などに置き、階間→LDK などの別換気・伝導で空気や熱が伝われば、LDK 側の温度を制御できます。床下空調・階間空調・ダクト経由の間接制御をそのままモデル化するための設計です。

```mermaid
flowchart LR
    subgraph remote["遠隔 set"]
        IN2["in/out = 階間"] --> AC2["aircon"]
        AC2 --> IN2
        IN2 -->|"別換気・伝導"| SET2["set = LDK<br/>温度制御対象"]
    end
    subgraph local["通常の再循環"]
        R["in/out/set = 同一室"] --> AC1["aircon"]
        AC1 --> R
    end
```

入力例（builder）: `set: "LDK"`, `in`/`out: "階間"`。省略時の `in`/`out` は `set` と同じ（再循環）です。遠隔 set での必要負荷の代替は §4.3 です。

### 1.3 熱ソルバとの接続と二系統の設定温度

エアコンが ON のとき、`set_node` は熱ソルバ内で固定温度行として扱われます（`solver/core/thermal/thermal_direct_build.cpp`, `thermal_direct_rhs.cpp`）。固定温度に使う値は実効設定 `graph[v_ac].current_pre_temp` です。エアコン制御が `current_pre_temp` を更新すると、次の再計算ではその値が新しい境界条件になります。`set_node.calc_t` は ON/OFF に応じて切り替えません。

| フィールド | 意味 |
|---|---|
| `current_requested_pre_temp` | スケジュールの要求設定温度。ON/OFF の再開判定もこれを見る |
| `current_pre_temp` | 熱ソルバ fixed-row に使う実効設定。能力制限と湿度優先の過冷却で動きうる |
| `aircon_control_state` | `Off` / `SetpointControlled` / `CapacityLimited` |

- 能力が足りる: 実効設定 = 要求設定。室温（`set_node`）はその温度に張る
- 能力が足りない: 実効設定だけを動かし、処理熱が能力上限になる点を探す。運転モードは固定する。上限不足では OFF しない
- タイムステップ先頭で実効設定は要求設定へ戻す。前ステップの能力制限を引きずらない

---

## 2. 揃えたいもの

1 タイムステップの採用状態では、次が矛盾しないことを目指します。

| 量 | 揃え方 |
|---|---|
| ON/OFF | 室温が要求から外れていれば運転し、設定を保てて負荷がほぼ零なら止める。逆符号負荷は停止する。能力の上限不足では OFF しない |
| 温度 | 能力が足りれば要求設定。足りなければ実効設定（能力制限） |
| 処理熱 | 熱回路網の運転点と潜熱処理から算定する。要求負荷や風量基準熱量とは区別し、最低能力ホールド時も実処理量を出力で確認する |
| 風量 | DUCT_CENTRAL の運転中だけ補正。負荷 0 なら `vol_zero`（既定 0）、定格以上なら設計風量、間は線形。正の小負荷には最低風量の下限を適用する |

「ぴったり」は、同じ呼び出しの中で 4 つを同時に書き換えることではありません。外側ループで **決める → 換気と熱を解き直す → もう一度見る** を、固定点が安定するまで繰り返すことです。採用される処理熱は、更新後の風量で解いた結果です。

ON/OFF と最低能力の扱いは `RAC`・`CRIEPI`・`DUCT_CENTRAL` で共通です。送風量を処理熱へ追従させるのは `DUCT_CENTRAL` だけです。

---

## 3. 評価の順序

### 3.1 なぜ同時に動かさないか

風量を変えると、移流とコイルの温度差が変わり、処理熱が変わります。処理熱が変わると、次の風量も変わります。ON/OFF や設定温度も同じ周で動かすと、原因が混ざって振動します。そのため空調評価は常にこの順で、後段は前段が変わったら走りません。

```mermaid
flowchart TD
    A["1. ON/OFF"] --> B{"変化?"}
    B -->|Yes| R1["換気・熱を解き直す"]
    B -->|No| H{"湿り空気・湿度優先の単一ダクトで<br/>吹出温度が探索範囲を下回り再試算？"}
    H -->|Yes| R1
    H -->|No| C["2. 能力制限<br/>（潜熱・supplyX を適用してから全熱を比較）"]
    C --> D{"変化?"}
    D -->|Yes| R2["換気・熱を解き直す"]
    D -->|No| E["3. DUCT_CENTRAL 風量"]
    E --> F{"変化?"}
    F -->|Yes| R3["換気・熱を解き直す"]
    F -->|No| OK["Accept"]
```

再熱のない冷房では、送風だけなら吹出温度は還気温度、除湿する場合の吹出温度はコイル表面温度以上です。過冷却探索中に $T_{out}<\min(T_{in}, T_{coil,min})$ となると、どちらの目標に対しても温度差の符号が決まります。この段階で過冷却探索を進めても、湿度残差の大きさから能力不足を決めることはできません。更新した候補は水分境界を含めて解き直し、通常の収支と制約を確認します。

風量は最後です。能力探索の途中では風量を固定します。停止したら風量補正には進みません。風量が変わったあとは、同じ関数の中で処理熱を再計算しません。固定風量なら `vol` を、ファンなら速度比を書き換えて外側ループへ戻り、新しい風量で圧力・温度・湿度を解いてから、もう一度 ON/OFF・能力・風量を見ます。目標が今の枝と許容内なら、それ以上は変えません。

この順序は採用状態を決める外側制御のものです。内側では `DUCT_CENTRAL` の暖房・冷房・AUTO について、候補の必要負荷が増風量を要求するとき、ファン PQ または固定流量枝を先に更新します（圧力計算無効の固定流量も対象）。候補温度を破棄し、候補負荷を無効化して再求解します。この再試行も内側反復上限に数え、外側の ON/OFF・能力・風量判定と最終状態の受理検査を必ず通します。能力探索中・停止中、暖房ファンの速度比区間探索中は先行補正を行わず、減風量は外側制御に残します。

### 3.2 実装の呼出順

エアコン制御は、圧力-熱の連成計算が一度落ち着いた後に実行されます。吹出湿度 `supplyX` が変化した場合も外側ループで再計算し、同一タイムステップの湿度連成へ反映します。

```mermaid
flowchart TD
    updateProps[時変プロパティ更新]
    coupledSolve[圧力と熱を連成計算]
    updateHumidity[湿度 x 更新]
    airconControl[エアコン制御とsupplyX適用]
    maybeRecompute{再計算が必要?<br/>ON-OFF/能力/風量/吹出湿度}
    updateConcentration[濃度 c 更新]
    writeResult[結果出力]

    updateProps --> coupledSolve
    coupledSolve --> updateHumidity
    updateHumidity --> airconControl
    airconControl --> maybeRecompute
    maybeRecompute -->|yes| coupledSolve
    maybeRecompute -->|no| updateConcentration
    updateConcentration --> writeResult
```

入口は `solver/simulation_aircon_iteration.cpp` の `runAirconIteration()` です。

1. `controlAllAircons()` で ON/OFF を決める
2. ON が安定していれば `checkAndAdjustCapacity()` で潜熱処理と `supplyX` の適用を行ってから全熱能力を比較する
3. 能力制限が安定していれば `checkAndAdjustDuctCentralAirflow()` で DUCT_CENTRAL の風量を合わせる（負荷は再評価するが `supplyX` を重複更新しない）
4. 各段階は `AirconStateProposal` を積み上げ、`AirconRecomputeReason` を OR 集約する
5. 優先順位 ON/OFF > Capacity > Flow > SupplyHumidity で再計算か Accept を決める

この優先順位は再計算理由の選択順であり、潜熱処理を最後に実行する意味ではありません。温度優先では `pre_rh` は室 RH 未達の評価用であり、潜熱モデルを上書きしません。

複数の個別機が同時に能力上限に達したときは、同じ室状態で各機の負荷を評価してから、1室ずつ実効設定を探索します。対象がすべて温度優先の RAC または CRIEPI で、吸込室が制御対象室と等しく、機器の全熱判定を使い、除湿の過冷却保持がないときは、制御対象室のキー順に探索します。機器名や入力配列順を変えても同じ室から処理するためです。室名を変えると探索順も変わり得ます。探索を保留した機器は連成計算後に再評価します。

同じ室を複数の機器で制御する場合の負荷分担は未定義です。同一の `set_node` に複数の空調機を指定した入力はエラーになります。隣室間の熱・水分の移動は通常の回路網で扱います。

メトリクスには種別カウンタに加え、次を記録します。

| キー | 意味 |
|---|---|
| `aircon_recompute_reasons_mask` | 観測した `AirconRecomputeReason` の OR |
| `outer_iterations` | 全タイムステップの外側反復の合計 |
| `outer_iterations_max` | 1 ステップあたりの最大外側反復 |
| `outer_iterations_mean` | 平均外側反復（`outer_iterations / solve_timesteps`） |
| `outer_iterations_ge3` / `_share` | 外側反復が 3 以上だったステップ数とその割合 |
| `aircon_capacity_recalc_share` | 空調再計算のうち能力制限起因の割合 |

`outer_iterations_mean` が 1〜2 なら、空調の再計算は計算時間の主因ではありません。`outer_iterations_ge3_share` と `aircon_capacity_recalc_share` がともに大きいときは、能力の探索に時間がかかっています。

---

## 4. 運転するか、止めるか

符号の約束は、暖房需要が正、冷房需要が負です。判定の正本は `aircon/aircon_onoff.*` です。`shouldUseRequiredHeat` が信頼条件、`inMinProcessHoldBand` が同符号の小負荷ホールド、`decide` が最終 ON/OFF です。`controlAllAircons` は材料を集めてこれらへ渡します。

```mermaid
flowchart TD
    M{"mode"} -->|OFF| Z["強制 OFF"]
    M -->|運転中かつ Qreq を信頼できる §4.1| Q{"符号付き必要負荷 Qreq"}
    Q -->|HEATING かつ Qreq > 1 W| ON1["ON 維持"]
    Q -->|COOLING かつ Qreq < −1 W| ON2["ON 維持"]
    Q -->|それ以外（ほぼ零・逆符号）| OFFQ["OFF"]
    M -->|OFF 中 / Qreq を信頼しない| T["室温 vs 要求設定の温度バンド §4.4"]
```

### 4.1 室負荷を使うとき

条件の規範は[仕様 §2.2](../../docs/specification/11_equipment.md#22-必要負荷による判定)です。

ON/OFF が室負荷 `required_heat_w` を使うのは、次がすべて揃ったときだけです。

- いま運転中で、熱ソルバが有限な `required_heat_w` を算出済み
- `set_node` が実効設定の近傍（`max(ε_T,ac, 1 K)`）
- 能力制限中ではない（実効設定を下げた拘束では Qreq が符号反転し、OFF↔ON 振動するため）
- 実効設定が要求から外れていない
- 処理風量がほぼ 0 ではない（`1e-4 m³/s` より大きい。固定温度行で室温だけ目標付近に見え、Qreq≈0→OFF→再ON となるのを防ぐ）

大きく外れている室温や、風量 0 付近の見かけ負荷では、温度バンドへ戻して ON/OFF の振動を防ぎます。負荷の許容幅は `kLoadDeadbandW = 1 W` で、カタログの `Q.min` は使いません。

### 4.2 最低能力（min_process）ホールド

規範は[仕様 §2.4](../../docs/specification/11_equipment.md#24-最低能力の扱い)です。`inMinProcessHoldBand`（`kMinProcessHoldRatio=1.2`）で保持を判定し、`RequiredHeatPlan::apply` で運転確定後に反映します。DUCT_CENTRAL・湿度制御・ideal_room_load では要求負荷を上書きしません。

ON/OFF 判定そのものではなく、要求負荷の置き換えと風量下限に使います。制御用の最低能力は `ac_spec.min_process.{heating,cooling}` [kW]、未指定時は `0.1×Q.rtd`（無ければ `0.1×Q.max`）です。

- 入る: 設定保持中に、暖房 `1 W < Qreq ≤ 1.2×min_process` / 冷房 `-1.2×min_process ≤ Qreq < -1 W`
- 維持: ホールド中は同符号でデッドバンド超なら `|Qreq|` の大きさによらず維持。フラグはタイムステップ先頭で落ちる（1.5 倍でも Qreq が風量変化で縁をまたいだため、倍率では出ない）
- 置き換え: 温度優先の `DUCT_CENTRAL` 以外の機種は、内部の要求負荷を符号付き最低能力へ置き換える。`DUCT_CENTRAL` は熱計算が求めた `required_heat_w` を保持し、最低能力は目標風量の下限に使う（負荷が増えたときの増速を妨げない）
- 適用しない: `Q.rtd` も `Q.max` も無い機種、湿度制御モード、`ideal_room_load`
- ほぼ零、および逆符号（暖房で負・冷房で正）は停止

固定点が二つに割れるのを避けるため、同符号の小負荷では止めない側を採ります。ただし、全機種の実処理熱量を常に最低能力へ拘束する式や、ステップ内の運転率を解く処理ではありません。

### 4.3 室負荷と計測コイル熱

コイルで「今運ばれている熱」と、設定を維持するのに「必要な熱」は別です。

- 還気・吹出が `set` に直結しているとき: `qOther = set_node 熱収支のうち空調ブランチ以外`、`required_heat_w = -qOther`。外皮・内部発熱・他室とのやり取りで決まり、風量にはほぼ比例しません。直結ケースではコイル熱を ON/OFF の正本に使いません（吹出温度が病的なときに符号が狂い得るため）。固定後の室温は常に設定付近なので、温度比較だけでは「暖房不要なのに ON 維持」を検出できません。
- 遠隔 set のとき: dual-row 後の `set` 収支はほぼ 0 になるため、還気→吹出のコイル処理熱量 `ρ·cp·|V|·(Tsupply−Treturn)`（湿り時はエンタルピー差）で代替します。この代替値は風量に比例し得ます。

吸込と吹出の状態と風量から求まる全熱 $Q_S + Q_L$ は、今コイルが運んでいる熱です。設定温度と吹出温度が固定されていると、顕熱はだいたい $Q \propto V$ です。この熱を風量の基準にすると $V \propto Q \propto V$ になり、唯一の安定点が 0 になります。固定温度の通常運転では、風量比に使いません。`set_node` がなく室温が自由なときだけ、計測全熱を負荷とみなします。

### 4.4 温度バンドと再起動

OFF 中、または Qreq を信頼しないときは、`set_node` 室温と要求設定 `current_requested_pre_temp` の差で判定します。幅・既定・通常暖房の再試行の規範は[仕様 §2.3](../../docs/specification/11_equipment.md#23-温度による判定と再起動幅)です。

| 仕様の項目 | 実装 |
|---|---|
| 幅 `max(ε_T,ac, Δ_band)` | `restartBandK()`（`aircon_onoff.cpp`）、既定 `kRestartBandK` |
| 通常暖房の判定 | `usesOrdinaryHeatingRestartBand()`（`aircon_onoff.h`） |
| 0.1〜0.5 K の再試行 | `kHeatingRestartBandsK` と `simulation_runner.cpp` の `TimestepAttemptStart`。回路網は `CoupledNetworkRuntimeState`、空調の継続状態は `AirconAttemptWarmState` |
| 往復の固定 | `OnOffHoldState`（`AirconTimestepSearches`。2回目の反転で `frozen`） |
| ノードの探索フラグ | `VertexProperties::aircon_step`（reset は代入。copy はこれと運転状態 6 項） |

### 4.5 逆モード吹出の OFF 再試行

規範は[仕様 §2.5](../../docs/specification/11_equipment.md#25-逆モード吹出の時間段階再試行)です。内側連成が領域外温度を棄却したあと、暖房ファン再試行でも拾えない逆向き（暖房 T < −80 °C、冷房 T > 120 °C）だけを `aircon::airflow::oppositeModeOutletAircon` が検出します。`OppositeModeOutletTemperatureError` は湿度風量候補の除外には使わず、`simulation_runner.cpp` の `TimestepAttemptStart` が時間段階開始状態を復元して対象機を `on=false` / `current_mode=OFF` にし、同じ時刻を 1 回だけ解き直します。記録は `timestep_retry_diagnostics` に `kind=cold_outlet_off_retry` 又は `hot_outlet_off_retry` として残します。採用した OFF 確定は metrics の `off_outlet_retry_accepted` と空調ログの警告でも出します。

---

## 5. 処理熱量の定義

顕熱 `sensibleHeatCapacity` [W] と潜熱 `latentHeatCapacity` [W] を区別し、どちらも処理熱量の大きさとして正値で扱います。acmodel 入力では `Q_S=顕熱`, `Q_L=潜熱`, `Q=Q_S+Q_L` を渡します。

`AirconController::calculateHeatCapacity()` の顕熱の基礎量は `rho_air * cp_air * |flowRate| * deltaT`（有効な向きのみ）です。`flowRate` は `in_node -> airconNode` の流量です。

- 暖房時: `deltaT = outletTemp - inletTemp`。出口温度 ≤ 入口温度のときは 0
- 冷房時: `deltaT = inletTemp - outletTemp`。入口温度 ≤ 出口温度のときは 0

`simulation.coupling.moist_enthalpy_enabled=true` のとき、全熱の正本は $Q = \dot m |h_\mathrm{in}-h_\mathrm{out}|$ （ $h=$ `archenv::total_enthalpy_from_x`、モード向きのみ正）です。吹出湿度 `supplyX` を `latent_method` または湿度制御で決めた後に全熱をエンタルピーから再計算し、顕熱/潜熱へ分解して出力・acmodel へ渡します。

潜熱方式と吹出湿度の境界更新（緩和・割線加速・飽和上限・`humiditySolveNode` による固定境界と混合未知数の切り替え）は[使い方 §5〜§6, §11](../../docs/aircon.md#5-潜熱処理モデル)と [moisture_network_phase1.md](moisture_network_phase1.md) が正本です。凝縮水量は `aircon_moisture_removal_kg_s` に記録し、吹出境界に織込み済みのため収支残差に二重計上しません。

湿り空気方式では、吹出湿度を更新するとエンタルピー収支を通じて吹出温度も変わります。湿度優先では `SupplyHumidityStep::contracting` を履歴の更新前に評価し、同じ運転点での単調な残差縮小が確認できた場合に限り目標値までの更新を許します。割線が示す歩幅が小さければその歩幅を使います。処理領域の切替時は従来の減衰と乾湿境界の保護を維持します。

---

## 6. 能力制限

### 6.1 上限の参照

上限・許容差・探索区間・停止条件の規範は[仕様 §4.1](../../docs/specification/11_equipment.md#41-能力制限)です。

`aircon::capacity::resolveMaxHeatCapacity()` が次の順で「最大処理熱量」を取得します。

```mermaid
flowchart TD
    A["Q.mode.max"] -->|あり・>0| USE["上限として使用 [kW→W]"]
    A -->|なし| R["Q.mode.rtd"]
    R -->|あり・>0| USE
    R -->|なし| B["Q.mode.mid"]
    B -->|あり・>0| USE
    B -->|なし| N["能力制限なし"]
```

以前は `max` 欠落時に `mid` へ直接フォールバックしていたため、DUCT_CENTRAL で定格 `rtd` 未満の中間能力に張り付き、設定温度補正ループが増えていました。比較する量は全熱（`Q_S + Q_L`）[W] です。湿度制御または物理コイルの冷房では、`capacitySearchTarget()` が最低コイル温度から求めた全熱でこの上限を締めます。機器定格 `Qmax` 自体は変えません。

### 6.2 超過時の設定温度補正

ON で全熱が上限を超えた場合、`checkAndAdjustCapacity()` は処理熱量が上限と等しくなる実効設定を求めます。暖房は設定を下げ、冷房は上げます。運転モードは固定し、ON/OFF は次の outer loop で再判定します。吹出湿度の固定境界は同じ関数の前段で `applySupplyHumidityBoundary()` が更新し、境界が動けば能力は見ません。湿度優先の過冷却はさみ打ちは `advanceHumidityOvercoolSearch()` が行い、1 台の能力上限探索は `advanceCapacityLimitSearch()`、湿度機の余裕回復は `recoverHumiditySpareCapacity()` です。探索区間の決め方は[湿度優先制御](hvac_constraints.md#湿度優先制御)を参照してください。

```mermaid
flowchart TD
    OVER["全熱 > Qmax"] --> U{"遠隔 set?"}
    U -->|Yes| BR["bracket 二分探索"]
    U -->|No| F["公式 findCapacityLimitedSetpoint"]
    F -->|有効| APPLY["effectiveSetpoint 更新<br/>再計算要求"]
    F -->|無効| BR
    BR --> CH{"setpoint 変化?"}
    CH -->|Yes| APPLY
    CH -->|No・収束| DONE["bracket 消去 / Accept 候補"]
```

1. **公式による補正**: `findCapacityLimitedSetpoint(...)` で、入口温度・風量・運転モードを固定した近似のもと、`heatCapacity <= maxHeatCapacity` となる setpoint を算出します。整合は outer loop の再計算で取ります。
2. **bracket 二分探索**: 公式で有効解が得られない場合、および遠隔 set では、熱ソルバの解（処理熱量）を使う二分探索に進みます。各試行は outer loop で熱・湿気を再求解します。

`advanceCapacityBracket()` は現在点の処理熱量で先に収束を判定します。機器定格を物理上限とし、従来の片側許容幅（定格の相対 0.1% + 絶対 1 W）を全幅として上限の内側に配置します。探索目標とその半幅を使うため、定格の上側に W 単位の許容幅を加えません。受入時は定格を検査し、数値残差（最大 0.001 W）のみ許容します。収束していれば設定温度は動かさず bracket を消し、再計算もしません。未収束のときだけ bracket を更新し、二分点または区間内の補間点などを試します。処理熱が上限の 2 倍を超えても能力判定を省略しません。

- 送風時の中立温度や湿度制御の局所区間を使わない場合の初期 bracket は ±10 K を起点に、顕熱近似で「能力以下の端」が見えるまで段階的に広げます（床 0 ℃ / 天井 50 ℃）
- bracket 幅が `1e-3 K` 以下（`rac_enthalpy_load` が真で両端の能力残差が異符号なら `1e-6 K` 以下）になった場合は、能力非超過側の端点を採用して `finalVerificationPending` を立て、熱計算の最終確認をちょうど 1 回行います。検証後に `Q <= Qmax + tol` なら終了。まだ超過なら bracket を拡張して再開し、拡張不能なら `CapacityConstraintUnresolved` で例外終了します（超過のまま Accept しない）
- 処理熱量が上限を下回る状態で bracket が残っている場合（設定を下げすぎて処理熱量が 0 に近い等）は、設定を戻す方向に bracket を更新して探索を継続します
- 補正後に設定温度が動いた場合は `adjustmentMade=true` を返し、外側ループが同じ timestep を再計算します
- `AUTO` は `prepareRuntimeContext()` 内で暖房/冷房に解決された後のモードを固定して探索します

---

## 7. DUCT_CENTRAL の風量

### 7.1 目標風量

規範は[仕様 §4.2](../../docs/specification/11_equipment.md#42-duct_central-の風量)です。

`model="DUCT_CENTRAL"` かつ運転中の機器について、ON/OFF と能力制限が安定したあとに 1 つの目標風量を決めます。単位は風量が `m³/s`、仕様の能力が `kW` です。`Q.rtd` または `V_inner.dsgn` が無い機種は補正しません。

$$
V = V_\mathrm{inner}.\mathrm{dsgn} \times \mathrm{clamp}\left(\frac{\max(Q_\mathrm{basis},\,\mathrm{min\_process})}{Q.\mathrm{rtd}\times 1000},\, 0,\, 1\right)\quad(Q_\mathrm{basis}\gt 0)
$$

| 負荷 $Q_\mathrm{basis}$ | 風量 |
|---|---|
| 0 | `vol_zero`（既定 0） |
| 正かつ `min_process` 以下 | `V_dsgn × min_process / Q.rtd` （最低風量） |
| `min_process` を超え $Q.\mathrm{rtd}$ 未満 | 線形 |
| $Q.\mathrm{rtd}$ 以上 | $V_\mathrm{inner}.\mathrm{dsgn}$ |

目標が `1e-4 m³/s` 未満なら 0 に切り捨て、極小差分では再計算しません。カタログ `Q.min` は風量床に使いません。ON/OFF ホールド履歴で風量を固定せず、下限の前後で連続な風量則とします。

ここでいう最大風量は $V_\mathrm{dsgn}$ です。 $V_\mathrm{rtd}$ や $V_\mathrm{mid}$ はモデル内部の定格・中間点用で、制御の上限ではありません。

### 7.2 基準熱量の切り替え

| 状態 | $Q_\mathrm{basis}$ | 理由 |
|---|---|---|
| 能力制限中 | `Q_max` | 処理熱も上限に揃える。計測熱で追従しない |
| 室温が要求に未達（暖房は 0.5 K を超えて低い、冷房は 0.5 K を超えて高い。一度入ったら設定到達まで維持。`kUnmetEnterK`） | `Q_max` | 追いつくまで設計風量側。0.5 K 縁での `|Qreq|↔Q_max` 振動を防ぐ |
| 設定を保持できている | `abs(required_heat_w)`。上限は `Q_max` | 室負荷は風量にほぼ比例しない |
| 上で室負荷が非有限 | `Q_max` | コイル熱へ落とすと 0 へ縮小する |
| `set_node` なし | 計測全熱 | 室温が自由 |

未達の判定は要求設定に対して行います。能力制限で実効設定をずらしているあいだは、未達でも能力制限側（`Q_max`）です。タイムステップ先頭で `CapacityLimited` と未達フラグは落ちますが、室温が要求に未達なら引き続き `Q_max` 基準とします。処理熱が物理上限を超えなければ、既存の状態・探索条件に従って能力探索の要否を判定します。

全館空調の風量は、家全体の暖房負荷ではなく、制御ノード（`set_node`）の設定維持負荷で決まります。その室の必要熱が小さい時刻は、吹出口全体の風量も一緒に小さくなります。

### 7.3 「最大」が二つある

能力の最大は `Q.max`（無ければ `rtd`）、風量の最大は `V.dsgn` です。比の分母は常に `Q.rtd` です。したがって `Q.max` が `Q.rtd` より小さい機種では、能力いっぱいでも風量は $V_\mathrm{dsgn} \times Q_\mathrm{max}/Q_\mathrm{rtd}$ であり、`V.dsgn` には届きません。

最低能力は別の量です。上限を緩めるために定格 `Q.rtd` を大きくしないでください。定格だけを 10 倍にすると、超過側の再計算は減りますが、同じ室負荷でも風量が約 1/10 になり、固定温度の移流が圧力・温度連成を壊します。

### 7.4 枝への載せ方

比 $\lambda = V/V_\mathrm{dsgn}$ を枝へ載せる方法は二つあり、空調機ごとに選びます。同じ枝に両方は載せません。温度のノード分けはどちらも同じで、空調機ノードは供給空気の温度、部屋は混合した室温です。処理熱・COP・吹出温度に使う処理風量は、どちらの方式でも吸込側です。いずれかの枝が変わった場合は `shouldRecompute=true` を返します。

**固定風量（既定）** — `vol` だけ、または省略したとき。

| 枝 | 種類 | 風量 |
|---|---|---|
| 吸い込み口 → 空調機 | `fixed_flow` | $+V$ |
| 空調機 → 吹出口 | `fixed_flow` | $+V$ |

`in` と `out` が同じ室でも、吹出を逆符号にしません。吸込だけが目標でも、吹出がずれていれば合わせて外側を解き直します。初期値は両方とも `vol`（未指定なら `1000/3600` m³/s）です。複数室へ分けるときは、この 2 本の合計を $V$ とし、室ごとの吹出に同じ $V$ を重ね書きしません。

**ファン PQ** — `p_max`・`p1`・`q1`・`q_max` が揃っているとき。`vol` が一緒に書いてあってもファン枝には書きません。

| 枝 | 種類 | 役割 |
|---|---|---|
| 還気 → 空調機 | `fan`（`subtype=aircon`）1 本 | 速度比で縮めた PQ。総風量の決まり |
| 空調機 → 吹出ノード | `pressure_loss`（`area` / `k_total` 省略時 `0.05` m² と `1`） | 短いつなぎ。目標 $V$ は書かない |
| 吹出ノード → 各室、各室 → 還気 | 利用者が書く `pressure_loss` | 総風量の分け前。抵抗が小さい室ほど多く通る |

$$
q' = \lambda\, q_\mathrm{rated},\qquad p' = \lambda^{2}\, p_\mathrm{rated}
$$

実風量は圧力計算との交点であり、ダクト抵抗によっては目標 $V$ と一致しません。この方式では圧力計算が必要です。 $\lambda = 0$ では流量側を 0 にします。定格の四点は保持し、毎ステップ定格から掛け直します（前ステップの曲線にさらに $\lambda$ を掛けない）。外側更新（`FanSpeedUpdate::Damped`）は、1 回目は旧速度比と目標速度比の中点へ、2 回目からは割線法で進めます（`FanSpeedFixedPoint`。歩幅は残差の 5 倍まで。残差が減らないとき、最低処理の保持が切り替わったとき、ファン枝が複数のときは中点）。履歴は時間ステップごとに捨てます。収束は更新前の速度比と目標との差で判定します。固定風量枝にはこの緩和を適用しません。暖房の速度比の循環と区間探索は [DUCT_CENTRAL §5.3](../../docs/duct_central_airflow_control.md#53-暖房時の速度比の循環と区間探索) です。

### 7.5 仕様風量の役割

| キー | 使い道 |
|---|---|
| `V_inner.<mode>.dsgn` | 制御の上限。送風機電力の設計風量 |
| `V_inner.<mode>.rtd` / `mid` | モデル内部の定格・中間点。運転風量そのものではない |
| `V_vent` | 換気分。`V_outer` とは別。未指定時は 0 |

決まった送風量はモデル内部で `m³/h` に換算し、吹出温度と送風機電力に使います。

---

## 8. 状態ごとの固定点

### 8.1 部分負荷（設定を保持できている）

- 温度 = 要求設定、処理熱 ≒ 室負荷
- 風量 = `V_dsgn × max(|Q_req|, min_process) / Q.rtd` （定格以上は `V_dsgn`）
- `|Qreq|` が `1.2×min_process` 以下でも同符号なら停止しない（§4.2）。ほぼ零・逆符号なら停止し、熱処理も風量補正もしない
- 再開は温度バンドのみ。残った室負荷では起動しない

室負荷は風量が少し変わっても大きくは動きません。外側を 1 回解き直せば、多くの場合風量はもう一致します。

### 8.2 能力制限

- ON のまま（要求設定には未達でも OFF しない）
- 実効設定だけを動かし、処理熱 = `Q_max`
- 風量 = $V_\mathrm{dsgn} \times Q_\mathrm{max} / Q_\mathrm{rtd}$ （比は 1 で頭打ち）

### 8.3 未達（まだ設定に届いていない）

- ON。室負荷が小さく見えても止めない
- 風量は `Q_max` 基準（追いつくまで設計風量側）
- 入るのは要求から 0.5 K を超えた未達。出るのは設定に届いたとき
- 出たあとは §8.1 に戻る

### 8.4 室温が自由（`set_node` なし）

- 風量は計測全熱に比例。正で `min_process` 以下なら最低風量
- 風量変更後に計測熱も変わるので、比が安定するまで外側を繰り返す

---

## 9. やってはいけないこと

- 固定温度のあいだ、計測コイル熱で風量を更新する。 $V$ が 0 へ縮む。
- 最低能力ホールドを ON/OFF 判定や実処理熱の固定と解釈する。停止可否・内部要求負荷の置換・実際の熱処理を区別する。
- 超過ループを減らすために `Q.rtd` だけを大きくする。風量の分母も変わり、同じ負荷で風量が小さくなる。
- 還気だけ風量を変え、吹出を初期 `vol` のままにする。室の出入りが一致しない。
- 同じ枝に固定風量とファン PQ を載せる。風量の決まりが二つになり、吸込と吹出がずれる。
- 各室の吹出枝に、室ごとの固定風量を書き込む。循環が室の数だけ並ぶ。
- `in == out` の吹出枝を、還気ペアの逆向きとして負号にする。循環が逆になる。
- ON/OFF・能力・風量を同じ周で一度に更新する。
- 風量を変えた直後の、古い風量で計算した処理熱を採用する。必ず解き直したあとの熱を使う。
- 停止直後のわずかな室負荷や、再起動幅以内の温度ずれで再起動する。

---

## 10. ac_spec リファレンス

### 10.1 共通事項

| 指定元 | キー | 説明 | デフォルト |
|---|---|---|---|
| builder 入力 | `aircon.model` | COP/電力推定に使うモデル種別 | 未指定時 `RAC` |
| solver 入力 | `nodes[].model` | 同上（parser が未指定時 `RAC` を適用） | - |

有効な値: `CRIEPI`, `RAC`, `DUCT_CENTRAL`, `LATENT_EVALUATE`。単位は `Q` / `P` / `P_fan` が [kW]、風量が [m³/s]。

| 共通の任意キー | 意味 |
|---|---|
| `min_process.{heating,cooling}` | 制御用の最低能力 [kW]。未指定時 `0.1×Q.rtd`（無ければ `0.1×Q.max`）。§4.2 |
| `latent_method` ほか潜熱のキー | `rh95`（既定）/ `bf` / `coil_aoaf` / `rh100`（`none`）/ `ideal_coil`。BF・コイル面積のキーと既定値は[使い方 §5](../../docs/aircon.md#5-潜熱処理モデル) |

カタログの `Q.<mode>.min` は性能同定（COP・部分負荷の折れ点）用であり、ON/OFF にも風量床にも使いません。

### 10.2 CRIEPI / RAC / LATENT_EVALUATE

| モデル | 必須 | 能力上限 |
|---|---|---|
| CRIEPI | `Q`, `P` の cooling/heating × `min`, `rtd`, `max`。`V_inner`, `V_outer` の cooling/heating × `rtd` | `max`（`mid` は通常使わない） |
| RAC | `Q`, `P` の cooling/heating × `rtd`, `max`。任意で `dualcompressor`（bool、容量可変型の切り替え） | `max` |
| LATENT_EVALUATE | `Q`, `P` の cooling/heating × `rtd`, `mid`, `min` 等。`P_fan`, `V_inner` の cooling/heating × `rtd`, `mid`, `dsgn` 等 | `max` → `rtd` → `mid` |

CRIEPI の最小形の例は [acmodel_overview.md](acmodel_overview.md) の「CRIEPI向けの例」を参照。

### 10.3 DUCT_CENTRAL

- 必須: 使用する運転モードごとに `Q.min/mid/rtd`、`P.rtd`、`P_fan.rtd`、`V_inner.mid/rtd/dsgn`。AUTO は冷暖房の両方が必要
- 数値は有限値とし、`0 <= Q.min < Q.mid < Q.rtd`、`P.rtd > P_fan.rtd >= 0`、風量は正値
- OFF 送風は冷房側の `P_fan.rtd` と `V_inner.dsgn` を使用し、暖房専用機では暖房側を使用。停止風量が 0 なら OFF 用の冷房仕様は不要
- 運転点入力 `InputData` では `V_vent`（換気分 [m³/s]）を使用可能。`V_outer` とは別入力で、既定は 0
- solver 制御では `Q.<mode>.rtd` と `V_inner.<mode>.dsgn` で処理熱量連動の送風量補正を行う（§7）
- 能力上限: `max` → `rtd` → `mid`（定格 `rtd` を優先。`mid` のみの仕様も可）

匿名化した機器仕様は [DUCT_CENTRAL カタログ](../../docs/duct_central_catalog.md)。

---

## 11. ログ

能力チェック時は `solver.log` に、aircon key、最大処理熱量、現在処理熱量（全熱、顕熱/潜熱内訳付き）、超過/OK、補正前後の設定温度、再計算要求の有無を出します。

```text
ac1 最大処理熱量=500.00W (Q.heating.max 基準), 現在処理熱量(全熱)=820.00W (顕熱=700.00W, 潜熱=120.00W) → 超過, 設定温度補正=26.00→23.41°C, 再計算要求
ac1 最大処理熱量=500.00W (Q.heating.max 基準), 現在処理熱量(全熱)=499.20W (顕熱=430.00W, 潜熱=69.20W) → 二分探索収束 設定温度=23.10°C（処理熱量≒最大能力）
```

飽和制約を適用した場合:

```text
[WARN] 顕熱優先の吹出飽和制約を適用: ac1 RH(model)=102.31% -> RH(out)=100.00%
```

DUCT_CENTRAL 風量補正:

```text
ac1 DUCT_CENTRAL風量補正: 基準熱量(能力上限)=3867.00W (計測=3866.27W), 風量 0.2800→0.1800 m3/s, 再計算要求
```

---

## 12. 残している近似と能力上限の解き方

### 12.1 残している近似

- 公式による能力補正は入口温度・風量・運転モードを固定した近似であり、連成系で setpoint と処理熱量の関係が完全単調とは限らない。最終整合は outer loop の再計算と bracket の最終確認で取る。
- 遠隔 set の `required_heat_w` はコイル熱の代替になり得る。そのときは室負荷と風量がずれ得る。
- 停止中の `fixed_flow` もファン曲線も、自動では 0 にしない。補正はしないが、直前の循環が残ることがある。
- ファン PQ では、交点の風量は目標 $V$ と一致しないことがある。処理熱に使うのは、圧力計算後の吸込風量である。
- `Q.max` と `Q.rtd` が違う機種では、「能力最大」と「風量最大」は一致しない。
- 風量補正は `model="DUCT_CENTRAL"` かつ運転中だけである。RAC と CRIEPI は最低能力の扱いだけを共有する。
- 全館空調の風量は制御ノード 1 室の設定維持負荷である。家全体の必要熱とは一致しないことがある。

### 12.2 能力上限の解き方と残る課題

能力が足りない時刻は、「設定温度を保つ」の代わりに「処理熱量が上限」を条件にし、室温を未知数に戻して解きます。条件の切替の数学は[混合相補性問題](../../docs/math/04_complementarity.md)です。

| 状態 | 拘束 |
|---|---|
| Off | `Qac = 0` |
| SetpointControlled | `Troom = Trequested` かつ `|Qac| <= Qmax` |
| CapacityLimited | `Qac = ±Qmax`、室温は設定から外れうる |

この条件を直接解く範囲と、実効設定温度を探して合わせる範囲があります。

| 対象 | 解き方 |
|---|---|
| 直接還気の電中研モデルの暖房（複数台を含む）、温度優先の直接還気 RAC・電中研モデルの冷房（複数台は条件付き） | 熱行列の中で能力の条件に切り替える（[1](hvac_constraints.md#1-直接還気の暖房能力)、[2](hvac_constraints.md#2-直接還気の冷房能力)） |
| 温度優先の単一ダクト機（顕熱・湿り空気方式） | 適用可能なら圧力・温度・速度比と同時に解く（[7](hvac_constraints.md#7-ダクト暖房の能力上限)、[8](hvac_constraints.md#8-ダクト冷房の能力上限)） |
| 湿度優先の単一ダクト機 | 外側で速度指令と実効設定温度を選び、内側は固定指令で試算。湿り空気方式も縮約 PTX を使用し、不成立なら逐次法に戻す |
| 上以外（RAC の暖房、直接射影の対象外の複数台冷房、湿度制御など）と、上の候補が不成立のとき | §6 の見積りと区間探索。各試行で熱・湿気を解き直す |

湿度優先で基準点・負荷点とも未達のとき、過冷却下限での追加探索は最低指令を必ず残す。その他は速度比を実風量比と仮定し、吸込温度から現在の温度降下をその比で割った値を引き、コイル制約による吹出温度下限で切り上げる。既存のコイル式で乾きと予測され、推定表面温度が吹出以下なら候補から外す。増風後も下限にあり低速の最良運転点よりRH超過が増えれば打ち切る。実風量と室温湿度の決定には回路網の再求解を要する。

送風電力の判定と停止試算の入口は `aircon::latent::settledDryFanTrial` を共用する。`dryFanSetpoint` は乾き送風で温湿度の目標が成立するときだけ、停止試算用の設定温度を返す。停止試算には通常の空調制御と収支検査を適用する。停止を試すときも未評価の風量候補は残す。停止で温湿度が未達なら残った候補を評価し、同じ乾き送風の判定を満たさなければ保存した送風候補を復元する。停止試算は繰り返さない。

ダクトの制約行と直接冷房の負荷射影は `aircon::capacity::dutyState` を共用します。湿度優先では[独立した要求探索](hvac_constraints.md#湿度優先制御)を使います。最短運転時間、再起動幅、スケジュールなどの履歴による判定は、外側の制御に残します。

計測値の見方は[計測値の一覧](api_reference.md#計測値-resultmetrics)、再計算の内訳は[空調の計測](aircon_constraint_profile.md)です。

---

## 13. 実装

- 外側の順: `solver/simulation_aircon_iteration.cpp`。各台への適用: `solver/aircon/aircon_controller.cpp`
- 判定: `aircon_onoff`（ON/OFF・最低能力ホールド・再起動幅）、`aircon_capacity`（能力制限）、`applySupplyHumidityBoundary`（吹出湿度の割線。歩幅は `SupplyHumidityStep`。境界が動けば能力は見ない）、`advanceHumidityOvercoolSearch`（湿度優先の過冷却。能力評価の前）、`capacitySearchTarget`（冷房コイル下限で能力上限を締める。機器 Qmax は変えない）、`advanceCapacityLimitSearch`（1 台の能力上限探索）、`recoverHumiditySpareCapacity`（湿度機の余裕回復。最初の 1 台だけ）、`aircon_airflow`（基準熱量と風量。決まった目標の書き込みは `applyDuctCentralTargetFlow`。内側増風は IncreaseOnly、外側暖房探索は Damped。除外条件は各呼び出し側）、`aircon_latent`（潜熱・吹出湿度）、`aircon_operating_point`（湿度制御の風量候補）
- 数値許容差: `aircon_tolerances.h`（温度 [K]・湿度・全熱）と `aircon_airflow.h` の `kFanRatioTol` など（風量 [m3/s]）。値は直書き 1e-N と同じ
- 通常暖房の再起動幅の再試行と逆モード吹出の OFF 再試行: `solver/simulation_runner.cpp` の `TimestepAttemptStart`（探索表は `aircon_timestep_state.h`、ノード探索は `AirconTimestepNodeState aircon_step`。検出は `aircon_airflow::oppositeModeOutletAircon`。記録は `timestep_retry_diagnostics`）
- 仕様の型と既定: `solver/types/aircon_types.h`
- 関連: [simulation_overview.md](simulation_overview.md), [simulation_loops.md](simulation_loops.md), [acmodel_overview.md](acmodel_overview.md), [builder_json.md](builder_json.md)

## 発停と保持の判定順（#422、v2.3.0 基準）

運転要求 current_mode、実際の発停 on、設定維持・能力制限の状態は別に扱う。下表は controlAllAircons が対象とする機器の判定順。熱源の性能式による区別よりも制御モード、ダクトの有無、発停履歴による区別が先に効く。

|順|対象と判定|保持・解除・履歴|
|---|---|---|
|1|停止から解き始めた機器は再起動幅の下限を0にする。通常暖房は暖房用の下限を優先する|温度許容値は維持する。必要熱量を信頼する温度幅は別に決める|
|2|制御間引き時は現状維持。通常は運転中で有効な必要熱量があり、実効設定付近で能力制限・設定乖離・過小風量がない場合に負荷で判定する|暖房は正、冷房は負、自動は絶対値。負荷が不感帯の境界に等しいときは停止側|
|3|負荷を採用できないときは要求温度との偏差で判定する|再起動幅の境界を含む内側と非有限温度は現状維持。外側は暖房で低温、冷房で高温、自動で両側が運転要求|
|4|湿度制御冷房では温度判定を冷却・除湿要求で補正する|湿度優先は過冷却下限を考慮。温湿度同時制御では再熱を考慮。温度用の反転保持は適用しない|
|5|間引き時以外は変更前の状態に応じて最小運転時間または最小停止時間を適用する|機器指定が全体設定に優先。明示0で無効。経過ステップ数が下限と等しければ切替可能|
|6|湿度制御以外で運転要求がOFF以外なら、同一時刻の再反転を抑える|初回の変更を記録し、再反転時に直前の状態を固定。仮停止・最低速度再試行は通常の反転として記録しない|
|7|確定した発停と実効設定を反映する|停止時に能力探索区間を破棄し要求設定に戻す。運転中の能力制限と過冷却保持は維持。開始時と終了時の発停が異なると継続時間を1にする|

通常の個別機では最低処理熱量の保持条件を満たすと符号付き下限で必要熱量を置き換える。DUCT_CENTRAL は元の負荷を維持し風量側に下限を適用する。理想室負荷は最低処理熱量を適用せず、必要熱量の信頼判定で処理風量も要求しない。複数台かつ湿度連成が有効なら全台の提案を揃えてから適用する。発停変更による探索履歴の破棄と最小継続時間の管理は独立している。
