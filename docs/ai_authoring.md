# AIにモデル作成と計算を依頼する

## 実行を依頼する例

> iguchi-lab/vtsimnx の使用版を記録し、examples/ai_input/minimal_room.json を基に、換気量を30、60 m³/hに変えて計算してください。給気と排気は同量にし、ほかの条件は固定してください。入力検査後に実行し、各時刻の室温、収支、警告、変更した入力と結果の保存先を示してください。実行できなければ未実行と明記してください。

端末を操作できるAIは[ローカルの手順](local_execution.md)で入力の検査、展開、計算、出力確認まで行えます。この例では給気と排気の両方の `vol` を、条件1では30/3600、条件2では60/3600 m³/sに設定し、室の気積 `v` は変えません。外気が室内より冷たいので換気量が大きいほど早く冷えることを確認します。

[一室の熱収支式](calculation_guide.md#一室の温度を手計算する)と照合した結果は次のとおりです。初期室温は20℃、外気温は5℃です。

| 給気・排気それぞれの風量 | 1時間後 | 2時間後 |
|---|---:|---:|
| 30 m³/h | 7.152℃ | 5.309℃ |
| 60 m³/h | 6.882℃ | 5.236℃ |

リポジトリを読めることと、プログラムを実行できることは別です。ソースとコンパイラ、ビルド済みソルバ、利用可能なHTTPサーバーのどれが使えるかを確認します。外部に入力を送る場合は利用者が許可した送信先だけを使います。実行環境がないときは、入力と再現手順を渡し、計算済みの数値と見積りを区別します。

> **使い方** — 人間が GitHub の URL を AI に渡して入力を作らせるときの指令です。入力の意味は [入力JSONの組み立て](ai_input_guide.md)。標準住宅の部品は `vt.standard_house`、組み立て例は [`examples/vs_simheat_sample.py`](../examples/vs_simheat_sample.py) と [SimHeat 比較ケース](vs_simheat_example.md)。

このページを先に読んでから、入力を書いてください。展開済みの巨大 JSON を一枚で書かないでください。

**対象版:** 利用している checkout の `pyproject.toml` と `git rev-parse HEAD`（または配布物の版・commit）。入力項目は [生成項目表](../engine/docs/raw_config_fields.md)、計算条件は [規範仕様](specification/README.md) が正本です。過去のPDFと現行コードを混同しないでください。

## 1. どの例を真似るか

| 頼まれたもの | 真似る場所 | 出力の形 |
|---|---|---|
| 一室、発熱、発湿、壁1面、RAC 1台 | [`examples/ai_input/`](../examples/ai_input/) | 短い JSON（または同じ内容の `dict`） |
| 二室の圧力差換気と濃度移流 | [`two_room_pressure_co2.json`](../examples/ai_input/two_room_pressure_co2.json) | 合成境界・短期JSON（下記） |
| 複数室の住宅、外皮、日射、スケジュール | `vt.standard_house` の部品と [`examples/vs_simheat_sample.py`](../examples/vs_simheat_sample.py) | 部品を選んで組み立てた Python |
| 湿度と建材の吸放湿 | [`examples/run_calc_humidity_moisture_minimal.py`](../examples/run_calc_humidity_moisture_minimal.py) | 実行コード |
| `vt.run_calc` の呼び方 | [`examples/run_calc_minimal.py`](../examples/run_calc_minimal.py) | 実行コード |

よく使う建物は `vt.standard_house` です。気積・層・庇・換気・空調は名前で選び、気象・日射は呼び出し側で載せます。換気回路やエアコンは取り出したリストを編集して差し替えます。キーの意味が分からないときだけ [早見表](node_branch_schema.md) と [単位](units.md) を見ます。

## 2. 住宅は層に分けて書く

`vt.standard_house` は、壁のすべての層温度を JSON に展開していません。人間が直せる単位の部品に分けています。同じ分け方にしてください。

```text
h.rooms / h.layers / h.shade / h.solar_plane
h.surface_types / h.surface_rows
h.compute_solar(dni, dhi) / h.compute_nocturnal(rn)  庇付き窓の列も含む
h.ventilation["24h"]     取り出したあと枝を足したり消したりしてよい
h.aircon["ac4"]          取り出したあと台数・機種を差し替えてよい
h.heat_source / h.humidity_source
h.WARMUP_START           simulation.warmup.start に渡す（12-15）
外部・地盤ノードは気象側。日射列は compute_solar に直達・拡散を渡す
```

面積は数値に潰さず、一般部／熱橋や窓控除が見える式のまま置きます。例: `8.74 * 0.83`、`(10.92 - 4.59) * 0.17`。

層構成を変えるときは `layers`、同じ壁を別の室に付けるときは `surfaces` の面積行だけを足します。

## 3. やってはいけないこと

- 層ノード・熱枝まで手で展開した JSON を書く（それは builder の仕事です）
- 寸法・隣接・窓面積が与えられていないのに、それらしい住宅を作り上げる
- 風量を m³/h のまま `vol` に入れる
- 未知のフィールドを JSON に足してごまかす。仮定は JSON の外に書く

足りない寸法・隣接・気象は、仮定した値と根拠を生成ログに残し、入力には入れた仮定だけを書きます。建物条件から JSON を自動で起こす処理は、この版にはありません。

## 4. 検査

API に届くときは、本計算の前に `POST /validate`（`unknown_keys=error`）と `POST /build` で直します。手順は [入力JSONの組み立て](ai_input_guide.md) の「本計算の前に検査する」です。

`vs_simheat_sample.py` と `standard_house_05p.py` は、`--output` で JSON 互換の入力を保存できます。保存した JSON は、次節の `python -m app.cli ... --validate-only` で検査できます。層の名前（`layers[].key`）は未知フィールドの扱いなので、標準住宅では `--unknown-keys` を付けず、[警告の内容](vs_simheat_example.md#7-実行時の確認ポイント)を確認します。HTTP で検査するときは `{"config": 保存した内容}` として `/validate` に送ります。

## 5. APIなしでモデルを検査・実行する

リポジトリのルートから実行します。Python環境に `.[local]` の依存を用意し、同じ版の `engine/build/vtsimnx_solver` を配置してください（[準備手順](../engine/RUN_FASTAPI.md)）。依存が配置済みなら、サーバー・APIキー・外部ネットワークは実行に不要です。機械可読仕様はサーバーを起動せず、実際に使用する Pydantic の型から生成します。

```bash
export PYTHONPATH="$PWD/engine"
python -c 'import json; from app.schemas.config import RawSimConfig; print(json.dumps(RawSimConfig.model_json_schema(), ensure_ascii=False, indent=2))' > raw-schema.json
python -m app.cli examples/ai_input/two_room_pressure_co2.json --validate-only --unknown-keys error --output checked.json
python -m app.cli examples/ai_input/two_room_pressure_co2.json --build-only --unknown-keys error --output built.json
python -m app.cli examples/ai_input/two_room_pressure_co2.json --unknown-keys error --output result.json
```

JSON Schema は型・単位（拡張属性）・既定・説明を含みますが、未知キーの扱いや参照・時系列長・物理条件の全てを保証するものではありません。先に厳密な検査を行い、`checked.json` の `ok`、`built.json` の `ok` と `config` を確認します。既存モデル由来の警告も黙って削除せず、キーの用途を確認してください。

二室の例は外部2 Pa/0 Pa、同温、室内AのCO₂初期1000 ppm・他420 ppmという**合成条件**です。外部からA、Bを経て外部へ流れ、各室の流入と流出が一致し、Aは徐々に希釈され、Bには濃度が移流します。実住宅の開口や実測結果ではありません。開口面積を変える場合は入力差分・流向・収支・濃度の傾向を確認します。

本計算の前に、入力条件、仮定・単位・境界、モデル部品、変更差分を提示し、短期計算の収支と異常値を確認します。結果の `result.status` と終了コード、`warnings`、`result.artifact_dir` のログ・schema・時系列を保存します。未収束や不合格を成功と報告せず、許容値・反復上限を変更して隠さないでください。年間計算では評価期間と助走期間を区別し、顕熱方式を既定とし、湿り空気エンタルピー方式は指定されたときだけ有効にします。

## 6. 標準住宅の変更を一条件に限定して比較する

[室間開口の感度例](../examples/ai_input/standard_house_opening_sensitivity.py) は、既存 `vt.standard_house` の個別空調（AC4台）または全館空調・全熱交換換気（⑤P）のモデルを再利用し、LD→台所の開口面積だけを 2.00→0.50 m²（α=0.65）に変えます。気象は合成の冬期72時間で、実測・実建具条件ではありません。既存カタログ由来の層ラベルは警告とともに別保存し、厳密検査を行い、rawおよび展開後の差分が対象開口面積だけであることを確認します。

```bash
PYTHONPATH=.:engine python examples/ai_input/standard_house_opening_sensitivity.py opening_individual --system individual
PYTHONPATH=.:engine python examples/ai_input/standard_house_opening_sensitivity.py opening_central --system central
```

入力・仮定・ハッシュ、builder展開結果、計算結果、室温・RH・開口の方向別風量・電力量を残します。LD・台所・和室・寝室・子供室1/2の独立空気質量収支、湿度の有限性等も確認します。熱・水分収支は既存の独立監査を再利用し、前時刻の出力がある2～72時間目に同じ基準（0.01 W、1e-8 kg/s、1e-6 kg/s）で検査します。各ケースの `artifact/` に solver の時系列・ログ・manifest をコピーします。助走なし短期の比較であり、異なる換気システム間や年間性能の評価には使いません。
