# 入力 JSON の雛形

[入力JSONの組み立て](../../docs/ai_input_guide.md) の用途別例です。一室や部品の形を教えるための短い JSON です。複数室の住宅はここに足し合わせず、`vt.standard_house` の部品を選びます。組み立ては [`../vs_simheat_sample.py`](../vs_simheat_sample.py) です。使い分けは [モデル作成を AI に頼むとき](../../docs/ai_authoring.md) です。`vt.run_calc` の実行コードは [`../run_calc_minimal.py`](../run_calc_minimal.py) です。

| ファイル | 足すもの |
|---|---|
| `minimal_room.json` | 一室・給排気バランス |
| `heat_source.json` | 発熱 [W] |
| `humidity_source.json` | 発湿 [kg/s] |
| `surfaces_wall.json` | 壁面 |
| `two_room_pressure_co2.json` | 二室の圧力差換気と CO₂ の移流（[説明](../../docs/ai_authoring.md#5-apiなしでモデルを検査実行する)） |
| `aircon_rac.json` | RAC 空調（`ac_spec` の `Q`・`P` に、冷暖房それぞれの `rtd` と `max` を書く） |

`standard_house_opening_sensitivity.py` は雛形ではなく、標準住宅の室間開口だけを変えて比べる実行例です（[説明](../../docs/ai_authoring.md#6-標準住宅の変更を一条件に限定して比較する)）。

風量 `vol` は m³/s です（30 m³/h = 0.008333...）。
