# 湿気回路網の実装

> **実装説明** — 支配式・離散式・合否・材料湿気容量の展開・潜熱連成モードと併用条件・収支内訳の規範は [仕様 第九章](../../docs/specification/09_moisture.md)、入力キーは [項目一覧](raw_config_fields.md)、空調の吹出湿度は [空調のモデルと制御 §6](../../docs/aircon.md#6-室の湿度と空調の吹出湿度) です。この文書はそれらを関数・型・ログに対応付けます。値や条件を変えるときは仕様とコードを直します。

現行の湿気回路網は線形 RC（換気移流・発湿・`moisture_conductance`・`moisture_capacity`）までです。非線形 HAM は扱いません（§4）。

発停の再試行では、乾き空気の蓄熱枝がなく水蒸気だけを蓄える節点（`vapourOnlyVertices`）に注意する。無風・無発熱で孤立した容積では水分保存から $x_{n+1}=x_n$、水蒸気エンタルピー保存から $x_{n+1}h_v(T_{n+1})=x_n h_v(T_n)$ となる。棄却した送風試算の絶対湿度で温度だけを先に解くと、潜熱差を水蒸気の小さい熱容量で負担して異常な温度になる。`restartVapourStorage` は圧力・温度・湿度の求解前に対象の未知湿度の初期値だけを $x_n$ に戻す。換気側も同期する。時刻末の状態を固定せず、水分源や通風があれば再求解で変化する。

```mermaid
flowchart LR
    AIR["空気ノード x"] --- K["moisture_conductance"]
    K --- MAT["材料ノード key_mx<br/>moisture_capacity"]
    VENT["換気移流"] --> AIR
    GEN["humidity_generation"] --> AIR
```

## 1. 呼び出しと連成

逐次法では、1 タイムステップの内側反復で `air (pressure) → thermal (temperature) → moisture (x)` の順に解き、有効な状態量の変化（潜熱 ON 時は潜熱変化も）で収束を判定します。反復は有効な状態量が2つ以上のときに働きます。`moisture_enabled=false` では湿気更新は外側ループで1回だけです。湿り空気方式と湿度依存密度では、先に縮約 PTX（水分収支から x を消去した圧力・温度の同時求解）を試します。水分の行列は `HumidityNetworkTerms` を共用します。条件は [仕様 第六章 §4.4](../../docs/specification/06_coupling.md#44-圧力温度湿度の同時求解)、ループ全体は [simulation_loops.md](simulation_loops.md) の「内側連成」です。

```mermaid
flowchart TD
    P["圧力 p"] --> T["温度 T"]
    T --> X["湿度 x"]
    X --> L{"latent_coupling_mode"}
    L -->|from_phase_change| H["顕熱は材料側、湿りエンタルピーは材料と空気の両側に反映"]
    L -->|disabled| D["Δp / ΔT / Δx で収束判定"]
    H --> D
    D -->|未収束| P
```

| 仕様の項目 | 実装 |
|---|---|
| 材料湿気容量の展開（仕様 §2.1） | `engine/app/builder/moisture_capacity.py`（`add_moisture_capacity`、`_normalize_moisture_capacity`、`derive_calc_x_from_moisture_capacity`） |
| 行列の組み立て（式 9-2） | `network/humidity_network.cpp`（`HumidityNetworkTerms`） |
| 直接法・合否（仕様 §5） | `core/humidity/humidity_solver.*`（`updateHumidityIfEnabled`）、`core/humidity/humidity_coupling.*`（`solveHumidityImplicitStep`） |
| 解の反映 | `VentilationNetwork::applySolvedHumidity`。`current_w` は `current_x` に追従 |
| 収支内訳（仕様 §7） | `evaluateMoistureBalanceTerms` → `MoistureBalanceTerms`（`HumidityNetwork::lastMoistureBalance()`） |
| 潜熱の熱源化 | `simulation_runner_helpers.*`（`m_phase = -materialPhaseChange`） |
| 連成設定の解析と併用検査 | `parser/sim_constants_parser.cpp` |
| `moisture_transfer_type` の検査 | `parser/branches_parser.cpp`（既定 `phase_change` は `types/graph_types.h`） |

## 2. 空調ノードの役割

入力上の空調は `calc_x=false` ですが、未知数か固定境界かは `humiditySolveNode()`（`network/humidity_network.h`）が運転状態で決めます。停止・暖房・AUTO の暖房側・除湿量ゼロの冷房は `airconHumidityPassthrough()` が真になり、混合未知数として解きます。実際に除湿している冷房だけが吹出湿度の固定境界です。同じ判定を求解・緩和・前時刻への復元・物理範囲検査で共用します。吸込・吹出の換気枝は常に湿気移流に含めます。

吹出境界の更新と受理時の検査は [仕様 第十一章](../../docs/specification/11_equipment.md) と [空調のモデルと制御 §11](../../docs/aircon.md#11-同一時間ステップ内の反復) です。

## 3. 補足

- `ventilation_branches[].humidity_source_type`（`vapor_injection`（既定）/ `room_evaporation` / `external_source`）は湿りエンタルピー方式で発湿エンタルピーを区別します。vapor_injection と external_source は target 温度の水蒸気注入、room_evaporation は外部熱供給のない室内蒸発と仮定します。顕熱方式は変更しません。raw 入力でも保持し、不正な値は検証エラーです。
- `simulation.coupling.humidity_solver_max_iter` は後方互換のため受理し、直接法では使わず WARN を出します。
- 旧 `transport` 層の湿気ソルバ入口は廃止し、`core/humidity/humidity_solver.*` に統一しています。

## 4. 将来課題

- 非線形 HAM（吸着等温線・ヒステリシス、温湿度依存物性、液水移動、結露・再蒸発）と多層壁の高忠実度湿気移動
- `vapor_diffusion` / `liquid_transport` / `sorption` 固有の移動式（現状は全て `kΔx`）
- 顕熱方式での `room_evaporation` 発湿の室内潜熱
