# 標準住宅での RAC と CRIEPI の年間比較（issue #146）

親 issue #71 の一環。建物・換気・空調スケジュールは [`vs_simheat_8760.json.gz`](../../engine/app/test_json/vs_simheat_8760.json.gz)（`standard_house_ac4`）を正本とし、4台すべてに同じ畳数・同じ `make_room_ac_spec(..., profile="standard")` の `Q`/`P`（メーカーB実機）を載せて、モデル種別だけ `RAC` と `CRIEPI` を切り替える。

## 比較の置き方

| 項目 | 内容 |
|---|---|
| 建物 | 標準住宅 AC4台（隙間換気なし） |
| 機種サイズ | 先行して **6畳**・**14畳**（`--tatami 6 14` 既定） |
| 仕様 | `vtsimnx.models.room_ac.make_room_ac_spec` の `standard`（RAC/CRIEPIで同一の catalog Q/P） |
| 室内外風量 | CRIEPI は catalog の `V_inner`/`V_outer`（6/14畳はメーカーB技術仕様あり）。RAC は風量キーなし |
| 指標 | 年間（または短縮期間）消費電力 [kWh]、暖房/冷房の電力加重平均 COP、合計ピーク電力 [W]、空調設定室の室温・（あれば）絶対湿度 |
| 極週 | 正本8760hの外気温から平均が最小/最大の **168h 窓** を記録。フル年実行時は `--extreme-week-metrics` で同じケースをその週だけ再計算可能 |

## 再実行

リポジトリルートで solver をビルドしたうえで:

```bash
# CI 向けスモーク（168h・6/14畳・各 RAC/CRIEPI）
python3 engine/tools/compare_rac_criepi_standard_house.py \
  --solver engine/build/vtsimnx_solver \
  --output /tmp/rac-criepi-quick \
  --quick

# フル年（8760h）— 時間がかかる
python3 engine/tools/compare_rac_criepi_standard_house.py \
  --solver engine/build/vtsimnx_solver \
  --output /tmp/rac-criepi-annual

# フル年 + 最寒週/最暑週の切り出し再計算
python3 engine/tools/compare_rac_criepi_standard_house.py \
  --solver engine/build/vtsimnx_solver \
  --output /tmp/rac-criepi-annual-weeks \
  --extreme-week-metrics
```

出力 `summary.json`（および `summary_{畳数}tatami.json`）に `extreme_weeks`・各畳数の `rac`/`criepi` メトリクスと差分 `delta` が入る。

## 結果メモ（プレースホルダ）

CI では `--quick` のみ実行する想定。**フル年の数値はローカルで上記 annual コマンド実行後に `summary.json` をこの節へ転記する。**

| 畳数 | 指標 | RAC（プレースホルダ） | CRIEPI（プレースホルダ） | Δ (CRIEPI−RAC) |
|---|---|---:|---:|---:|
| 6 | 年間電力 [kWh] | — | — | — |
| 6 | ピーク電力 [W] | — | — | — |
| 6 | 暖房 COP（加重平均） | — | — | — |
| 14 | 年間電力 [kWh] | — | — | — |

極週の転記は `comparisons[].periods.week_coldest` / `week_hottest` を参照。

## テスト

```bash
python -m pytest engine/tests_py/test_rac_criepi_standard_house.py -m "not physics"
```

solver がある環境では `-m physics` の2時間スモークも通る。