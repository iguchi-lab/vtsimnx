# DUCT_CENTRALモデル検証メモ（pyhees整合）

このドキュメントは `acmodel::DuctCentralModel` の実装を、pyhees（主に 4_2_a / 4_2_b / 4_2）に合わせるための実装方針と、回帰テストの観点をまとめたものです。

制御側の風量連動は [`aircon_control.md`](aircon_control.md) / [`acmodel_overview.md`](acmodel_overview.md) も参照してください。

```mermaid
flowchart LR
    Q["処理熱量 Q"] --> R["ratio = clamp(Q/Qrtd,0,1)"]
    R --> V["V = Vdsgn × ratio"]
    V --> EDGE["fixed_flow 更新"]
    EDGE --> OUT["外側ループ再計算"]
```

## 1. 検証対象と単位

- 実装: `engine/acmodel/duct_central_model.cpp`
- 回帰テスト: `engine/solver/tests_cpp/test_acmodel_core.cpp`
- 主要単位:
  - 能力 `q_*`: `[W]`
  - 電力 `E_E_*`: `[kW]`（= `kWh/h` と数値的に同値）
  - 風量 `V_*`: モデル内部は `[m3/h]`（入力 `InputData` は `[m3/s]`）

## 2. pyhees整合の主要ポイント

### 2.1 送風機電力（式(37)(38)）

`calculateFanPower()` は以下の形を採用:

- `E_fan = (P_fan_rtd - f_SFP * V_vent) * ((V_supply - V_vent)/(V_dsgn - V_vent)) * 1e-3`
- `f_SFP = 0.4 * 0.36`
- `q_hs > 0` のときのみ加算、最終的に `max(0, ...)`

### 2.2 デフロスト境界（式(24)）

暖房のデフロスト補正は pyhees 条件に合わせて:

- `Theta_ex < 5`
- `h_ex > 80`

のとき `C_df_H = 0.77`、それ以外は `1.0`。

### 2.3 冷房の顕熱伝達率（式(36a)(36b)）

冷房側の `alpha_c_hex_C` は pyhees と同じ式（不要な係数拡大なし）:

- `alpha_dash_c_hex_C = 0.050 * log((max(V,400)/3600)/A_f_hex) + 0.073`
- `alpha_c_hex_C = alpha_dash_c_hex_C * (c_p_air + c_p_w * X_in)`

この部分は過去にスケーリング差（`*1000`）がずれ要因になったため、回帰で監視する。

### 2.4 JIS 定格点の COP（issue #127）

JIS 定格点でもカタログ COP（`Q.rtd/P.rtd`）には一致しない。pyhees の定義どおりである（[仕様 §5.1](../../docs/specification/12_power.md#51-jis-定格点の-cop)）。

- 送風機（式(37)(38)）は `V_dsgn` を基準とし、定格理論効率（式(21)）は `V_rtd` で評価する。V=V_rtd では送風機が `P_fan.rtd*V_rtd/V_dsgn` となる。
- 暖房は、JIS 条件・V=V_rtd で圧縮機が `P.rtd - P_fan.rtd` に一致する。
- 冷房の定格理論効率は、潜熱を含むコイル条件（吸込27°C・X=0.010376）で求める。運転点の表面温度は `Q_S` だけから求めるので、圧縮機が `P.rtd - P_fan.rtd` に一致するのは顕熱比が約0.81のときに限られる。`Q_S=Q` とするとCOPは約22%低い。

## 3. V_ventの扱い

- `InputData.V_vent` は `V_outer` と独立入力（換気分）
- モデル既定値は `0 m3/h`
- `V_vent = 0` は「有効入力」として扱う（未入力扱いにしない）

## 4. テスト戦略（現行）

`test_acmodel_core.cpp` の DUCT_CENTRAL ブロックで以下を確認:

- 暖房/冷房の代表点で合計電力回帰
- 送風機電力と圧縮機電力をログから分離して個別回帰
- `V_outer` を変えても結果不変（`V_vent` と分離されていること）
- `V_vent=0` 明示と未指定相当の同値
- デフロスト境界（`h_ex=80%` と `>80%`）
- JIS 定格点の内訳（issue #127）：暖房の圧縮機は `P.rtd - P_fan.rtd`、送風機は `P_fan.rtd*V_rtd/V_dsgn`。`V_dsgn=V_rtd` の仕様では、暖房 COP がカタログ値に一致する。冷房では、カタログ値に一致する顕熱比が 0.80〜0.82 の範囲にあることを確認する

### テスト専用ルール（本体非適用）

ユーザー検証条件の再現のため、テスト内に限って:

- `V_supply < 160 m3/h` の場合に `V_vent = 160 m3/h` を与える

というケースを追加している。これは本体実装の仕様ではなく、比較検証のためのテスト条件。

## 5. 代表条件の数値例（回帰基準）

`test_acmodel_core.cpp` で固定回帰している代表条件を、目視確認しやすい形で記載する。

### 5.1 暖房代表ケース

- 条件:
  - `T_ex=5.0 [C]`, `X_ex=0.00323876656421882 [kg/kg(DA)]`
  - `T_in=22.0 [C]`, `X_in=0.005951687755383225 [kg/kg(DA)]`
  - `Q_S=10290.845978768577 [W]`, `Q_L=0 [W]`
  - `V_supply=1000.0 [m3/h]`, `V_vent=0 [m3/h]`
- 期待値（pyhees整合）:
  - 送風機電力: `0.1846161164527157 [kW]`
  - 圧縮機電力: `6.098531986067536 [kW]`
  - 合計電力: `6.2831481025202525 [kW]`

### 5.2 冷房代表ケース

- 条件:
  - `T_ex=35.0 [C]`, `X_ex=0.0214 [kg/kg(DA)]`（RH60%相当）
  - `T_in=28.0 [C]`, `X_in=0.024076270392002996 [kg/kg(DA)]`
  - `Q_S=4237.407167728237 [W]`, `Q_L=11160.164817251673 [W]`
  - `V_supply=1000.0 [m3/h]`, `V_vent=0 [m3/h]`
- 期待値（pyhees整合）:
  - 送風機電力: `0.18468373467674887 [kW]`
  - 圧縮機電力: `4.87088875570805 [kW]`
  - 合計電力: `5.055572490384798 [kW]`

## 6. 変更時チェックリスト

- DUCT_CENTRALを変更したら必ず `vtsimnx_solver_cpp_test_acmodel_core` を実行
- 送風機・圧縮機の内訳回帰が両方通ることを確認
- 風量単位（`m3/s` 入力、`m3/h` 内部）を再確認
