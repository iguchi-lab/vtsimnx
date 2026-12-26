# examples

実行できるサンプルです。入力の意味は [`../docs/ai_input_guide.md`](../docs/ai_input_guide.md) を先に見てください。部品の JSON と住宅1棟の Python をどう使い分けるかは [`../docs/ai_authoring.md`](../docs/ai_authoring.md) です。

## 収録

| パス | 内容 |
|---|---|
| `run_calc_minimal.py` | 一室・給排気バランスの最小実行（`vt.run_calc`） |
| `run_calc_humidity_moisture_minimal.py` | 湿気（`calc_x`）と壁材の吸放出 |
| [`standard_house_05p.py`](standard_house_05p.py) | 標準住宅の派生例⑤P。全館空調、各階の全熱交換換気、風圧と隙間を含む年間計算 |
| [`vs_simheat_sample.py`](vs_simheat_sample.py) | 標準住宅の基本ケース（AC4台）。`vt.standard_house` の部品を選んで組み立てる |
| [`ai_input/`](ai_input/README.md) | 一室・発熱・壁1面などの JSON 雛形と、標準住宅の1条件だけを変える感度例 |
| [`solver_only/`](solver_only/) | 展開済み JSON を C++ ソルバへ直接渡す最小例（[説明](../engine/docs/solver_only.md)） |
| `schur_05p.py` | 開発用。⑤Pの外皮で、放射の等価変換と壁体の消去が元の行列と一致するかを確かめる（`scipy` が必要） |

## 置き方の目安

標準住宅の例の違いと、版の比較に使う保存済み入力との関係は [標準住宅の計算例](../docs/vs_simheat_example.md) を参照してください。

- 利用者がそのまま実行できる例を置く
- 1ファイル1テーマ（例: 最小 `run_calc`、`surfaces` 利用、スケジュール利用）
- ファイル名は内容が分かる名前にする
  - 例: `run_calc_minimal.py`, `run_calc_humidity_moisture_minimal.py`
- そのまま `python` で実行できる形にし、`!pip` などノートブック専用の書き方は入れない

## 実行時の前提

- `vtsimnx` をインストール済みであること
- `vt.run_calc(...)` を使う例は、別途 API サーバー（`engine/`）が起動していること

## 実行方法

### ローカル環境（推奨）

```bash
export VTSIMNX_API_URL=http://127.0.0.1:8000
python examples/run_calc_minimal.py
python examples/run_calc_humidity_moisture_minimal.py
```

### 標準住宅の基本ケース（個別空調4台）

気象データは同梱していません。利用条件を確認した HASP 形式のファイルを用意してください。

```bash
python examples/vs_simheat_sample.py /path/to/weather.has --run --results results_ac4
```

年間の消費電力量と平均室温を表示し、主な系列を CSV に保存します。`--output house_ac4.json` を付けると入力 JSON を保存します。`--run` を付けなければ API には送信しません。入力 JSON は気象の時系列を含むので、公開しないでください。SimHeat と比べる場合は、両方で同じ気象データを使います。

### 全館空調と全熱交換換気の例（⑤P）

[standard_house_05p.py](standard_house_05p.py) は `vt.standard_house` の部品から、東京の標準住宅の年間入力を組み立てます。利用条件を確認した東京の2020年版標準気象ファイル `36301120_SE.has` を手元に用意してください。気象データは同梱していません。

```bash
python examples/standard_house_05p.py /path/to/36301120_SE.has --output house_05p.json
```

この操作はAPIに送信しません。出力は `vt.run_calc` に渡す設定辞書です。気象の時系列を含むため、保存先は公開対象から外してください。既存ファイルは上書きしません。計算する場合はAPIの接続先を `VTSIMNX_API_URL` に設定し、認証が必要なら `VTSIMNX_API_KEY` も環境変数に設定します。

```bash
python examples/standard_house_05p.py /path/to/36301120_SE.has --run
```

- 外皮は基礎断熱、UA 0.45 W/(m²·K)、C 0.59 cm²/m²。窓のU値は1.70 W/(m²·K)。ηAC 1.0 は等級7の参照窓の SCR と SCC を比例調整した感度計算の目標値です。暖房期の日射取得も変わります。
- 空調機は LD で温度を制御し、2階ホールから吸い込み、7系統で送風します。LD と台所、1階と2階のホール間は開口を残し、追加の室間混合は設定しません。
- 全熱交換器は各階1台で、温度交換効率0.74、湿度交換効率0.65です。給排気の風量はファン特性と圧力差で決まります。風向と風速は同じ気象ファイルを使います。
- 入力は29節点、260面、換気408枝です。建物の助走408時間を除いた8,760時間を評価します。温湿度の比較には各室の `thermal_temperature` と `humidity_x`（kg/kg′）を使い、各時刻の相対湿度を `vtsimnx.archenv.relative_humidity_from_humidity_ratio` で求めます。

### Colab で実行する

リポジトリを取得し、API の URL を環境変数に設定してから、同じコマンドを実行します。手順は [標準住宅の計算例](../docs/vs_simheat_example.md#colab-で実行する場合) にあります。
