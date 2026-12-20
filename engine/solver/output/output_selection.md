# 出力系列と列の選択

ソルバー入力 JSON の simulation.output_selection を省略すると従来どおり全出力する。
室温・絶対湿度・空調負荷・電力を残す例（simulation 内の抜粋）。

```json
{"output_selection":{"thermal_temperature":true,"humidity_x":true,"aircon_sensible_heat":true,"aircon_latent_heat":true,"aircon_power":true}}
```

節点・枝の指定例。全出力時の schema.json の series 名と keys の文字列を使用する。

```json
{"output_selection":{"thermal_temperature":["LD","寝室"],"vent_flow_rate":["LD->寝室"]}}
```

true はその系列の全列を残す。配列指定でも列順は全出力時と同じ。未知の系列・列、重複指定、空の指定はエラーになる。
未指定系列は空ファイルとなり、通常の系列は keys が空になる。任意系列 vent_mass_flow_rate はキーが空ならスキーマから省略される。
③-1 では診断後の書き込み直前に絞り込むため、収集と型変換は全列について行う。
