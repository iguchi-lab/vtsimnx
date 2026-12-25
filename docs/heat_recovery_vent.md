# 熱交換換気（顕熱・全熱）

**年間比較の読み方**　[v2.4.0 の年間104条件](releases/v2.4.0.md#最終候補の年間104条件2026-12-25確認)と[v2.3.0 の48条件](records/tokyo_v2.3.0.md)の全館は全熱交換換気あり、個別は全熱交換換気なしです。各条件の新旧版を比較する検証であり、両方式の差から換気単独の効果は分離できません。

住宅用機器の公表仕様と入力への対応は [全熱交換器の仕様調査](erv_catalog.md) を参照。

> **使い方** — 先に [入力JSONの組み立て](ai_input_guide.md)。正本は [builder_json.md](../engine/docs/builder_json.md) §11.0。

エアコンのような室温制御ではありません。外気と還気のあいだで熱（全熱時は湿気も）を回収し、給気の温湿度境界を決めます。`recovery` が `sensible` なら顕熱だけ、`total` なら顕熱と湿気です。

規範は[仕様 第十一章 §5](specification/11_equipment.md#5-熱交換換気の境界)、モデル全体との関係は技術文書 v3.5 第9章です。

## 1. 顕熱と全熱のちがい

| `recovery` | 意味 | 給気温度 | 給気絶対湿度 |
|---|---|---|---|
| `sensible`（既定） | 顕熱交換 | \(\eta_t\) で回収 | 外気のまま（\(\eta_x=0\)） |
| `total` | 全熱交換 | \(\eta_t\) で回収 | \(\eta_x\) で回収 |

全熱は「顕熱＋潜熱」である。冬に室内の熱と水分を外気側へ移すと、給気は温められ湿度も上がる。夏はその逆になる。

別名: `sensible` ← `顕熱` / `hrv`、`total` ← `enthalpy` / `全熱` / `erv`。

## 2. ポート（OA / SA / RA / EA）

いずれも既存の `nodes[].key` を指す。

| ポート | 意味 | 個別キー | 短縮形 |
|---|---|---|---|
| OA | 外気取入 | `oa`（`outdoor`） | `outdoor` |
| SA | 給気先 | `sa`（`out`） | `room` |
| RA | 還気元 | `ra`（`in` / `return` / `room` / `set`） | `room` |
| EA | 排気先 | `ea`（`exhaust_out`） | `outdoor` |

- 短縮: `outdoor` + `room` → `oa=ea=outdoor`, `sa=ra=room`
- 個別: 給気と還気を別室・別チャンバにできる

展開後の空気経路:

```
OA ──► {key}（給気境界ノード, type=hrv） ──► SA
RA ──► {key}_exhaust（排気ジャンクション） ──► EA
```

## 3. 給排気状態の式

圧力求解で得た正方向の給気・排気質量流量を m_S、m_E とする。両方が正なら m_eff=min(m_S,m_E)、それ以外は0。給気と排気の温湿度を次式で求める（f_S=m_eff/m_S、f_E=m_eff/m_E、分母が正でなければ0）。

- 給気温度: T_H = T_OA + η_t f_S (T_RA − T_OA)
- 排気温度: T_E = T_RA − η_t f_E (T_RA − T_OA)
- 給気絶対湿度: x_H = x_OA + η_x f_S (x_RA − x_OA)
- 排気絶対湿度: x_E = x_RA − η_x f_E (x_RA − x_OA)

効率は0..1（既定は η_t=0.7、全熱時 η_x=0.6、顕熱時 η_x=0）。小さい方の質量流量基準の効率とする。給排気バランス時は従来の給気側効率に一致する。不均衡時の給気側効率のカタログ値は試験風量比で換算する。逆流時は回収なしで逆向き上流の状態を通す。

湿りエンタルピー方式では排気温度のみ湿り空気の比エンタルピー収支から求め直す。熱交換器内の結露・着霜・蓄湿は未実装であり、飽和を超える条件の評価には注意が必要。給排気の温湿度境界を反復中に更新し、室の状態は移流で変わる。熱交換器の湿度境界は室の収束許容値と 1e-8 kg/kg(DA) の厳しい方で収束判定する。

## 4. 回収熱量の出力

系列キーは機器の `key`。単位は W（[`units.md`](units.md)）。

| 系列 | 内容 |
|---|---|
| `hrv_sensible_heat` | m_S × c_pa × (T_H − T_OA) |
| `hrv_latent_heat` | m_S × L_v × (x_H − x_OA)（顕熱時は0） |

質量流量は移流と同じ密度補正を使う。回収なしの場合は0。正の値は外気を暖める・加湿する方向、冷房期は符号が反転しうる。両出力の和は水蒸気顕熱を含む厳密なエンタルピー差ではない。

## 5. 入力例

### 5.1 全熱・固定風量（同一室）

```python
"heat_recovery_vent": [{
    "key": "ERV1",
    "outdoor": "外部",
    "room": "LD",
    "recovery": "total",
    "eta_t": 0.75,
    "eta_x": 0.65,
    "vol": 150 / 3600,  # m³/s
}]
```

湿度を解く場合は室側に `calc_x=true`（または湿気容量展開）が必要である。全熱回収は給気の \(x\) 境界を動かすため、湿度計算 OFF だと潜熱側の効果は室へ伝わらない。

### 5.2 全熱・ポート分離

```python
"heat_recovery_vent": [{
    "key": "ERV1",
    "oa": "外部",
    "sa": "給気チャンバ",
    "ra": "還気チャンバ",
    "ea": "排気口",
    "recovery": "total",
    "eta_t": 0.8,
    "eta_x": 0.5,
    "vol": 200 / 3600,
}]
```

### 5.3 顕熱・給気／排気ファン PQ

```python
"heat_recovery_vent": [{
    "key": "HRV1",
    "oa": "外部",
    "sa": "廊下",
    "ra": "LD",
    "ea": "外部",
    "recovery": "sensible",
    "eta_t": 0.7,
    "supply":  {"p_max": 100.0, "p1": 50.0, "q1": 0.05, "q_max": 0.12},
    "exhaust": {"p_max": 90.0,  "p1": 45.0, "q1": 0.04, "q_max": 0.11},
    "area": 0.05,
    "k_total": 1.0,
}]
```

`supply` / `exhaust` はファン PQ 用であり、ポート名ではない。片方だけ指定するとエラーになる。PQ 時は関連ノードの圧力を未知数として解く。

## 6. エアコンとの関係・制約

- 熱交換換気は ON/OFF・設定温度・能力制限を持たない。常時、効率一定の受動回収である
- バイパス、着霜防止、ファン電力、効率の温湿度依存は未実装
- ダクト中央空調の `V_vent`（ファン電力用）とは別物である
- 実装: builder `engine/app/builder/heat_recovery_vent.py`、solver `engine/solver/hrv/`

## 7. 関連文書

| 文書 | 内容 |
|---|---|
| [`../engine/docs/builder_json.md`](../engine/docs/builder_json.md) §11.0 | 入力フィールド正本 |
| [`builder_input_quickstart.md`](builder_input_quickstart.md) | 入力の組み立て |
| [`units.md`](units.md) | 出力単位 |
| [`aircon.md`](aircon.md) | 空調の湿気境界（別設備） |
