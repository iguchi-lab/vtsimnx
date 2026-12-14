# 換気の質量流量収支を既定にする（#155 最終段）

## 判断

[第4段の記録](vent_mass_balance_house_2026-12-14.md)で、外気に面した開口を含む実住宅の年間比較と開口密度の整理を行ったうえで、**物理的に正しい質量流量収支を既定**とし、体積収支は `simulation.ventilation_balance: "volume"` の互換指定に残す。

| 入力 | 意味 |
|---|---|
| キー省略 | `"mass"` と同じ（圧力・移流・空調の ṁ、`vent_mass_flow_rate` 出力） |
| `"mass"` | 上と同じ（明示） |
| `"volume"` | v1.11.0 以前のキー省略と同じ体積収支・移流 ρ₀·Q。`vent_mass_flow_rate` は出さない |

`ventilation_opening_density` は mass 経路（キー省略を含む）でのみ指定できる。キー省略＝mass なので、opening_density 単独指定は builder で許可する。

## 移行

- 旧版とビット単位で揃えたい試験・再現計算・ベンチマークには **`ventilation_balance: "volume"`** を付ける。
- キーを付けないと換気・移流・空調処理熱・出力系列が変わる。v1.11.1 の [リリースノート](../releases/v1.11.1.md) を参照。

## ε_v 方針

Ceres の停止条件（勾配許容・パラメータ許容）は**変更しない**。ε_v=1e-12 m³/s のような極端な許容は通常不要であり、既定 mass でも代表入力の ε_v でよい。`multinode_236_year` を ε_v=1e-12 で mass 解きしたときの1時刻不合格は既知の端ケースとして文書・pytest に残す（[第4段の記録](vent_mass_balance_house_2026-12-14.md) §運用）。

追補（同日）: キーを付けずに同梱サンプルを実行すると止まるため、年間サンプル3件（`multinode_236_year`・`onenode_239_year`・`onenode_fan_236_year`）の ε_v を 1e-12 → 1e-11 にした。1e-11 では mass で3件とも全時刻合格し、`multinode_236_year` の圧力計算時間は volume・1e-12 と同程度（約 6 s）。mass で ε_v<1e-11 を指定すると builder が警告する。1e-12 の端ケースを確かめる pytest と、記録を再現する計測ツールは、1e-12 を明示して使う。

## 実装の要点

- C++: `SimulationConstants.ventilationMassBalance` の既定 `true`。パーサはキーなしで mass、明示 `"volume"` で false。
- 成果物: `vtsimnx_app` はパーサ前に JSON を見て、`"volume"` 以外は `vent_mass_flow_rate` 用ファイルを開く。
- Python: Pydantic の説明と opening_density の検証（`"volume"` のみ拒否）。

## 関連

- #155 最終段（本変更）
- #228 空調処理熱量を ṁ に揃える（既に main マージ済み）
- 親 #88 の換気質量収支項目