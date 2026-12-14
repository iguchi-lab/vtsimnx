# ソルバ入力の時系列を float64 バイナリで渡す（#203 第1段）

本記録は、opt-in の入力形式を追加した時点の設計と計測である。既定（全 JSON 入力）は変えていない。計測値は [`validation/solver_input_binary_series_2026-12-14.json`](validation/solver_input_binary_series_2026-12-14.json) に保存した。計測は `4ad8d41` に本変更を加えた作業ツリーで行った。

## 1. 目的と範囲

標準住宅の年間計算では、ソルバに渡す入力 JSON が約 47 MB になり、大半はノード・枝の 8760 点の時系列である。第1段では、時系列を float64 の連続配列ファイルに分け、JSON にはメタデータだけを残す経路を opt-in で追加する。

- Python の書き出し（`json.dump`）と、C++ の入力全体の parse（`load_input`）を減らす。
- ソルバ内部の扱いは変えない。C++ は読み込み直後にプレースホルダを数値配列へ戻し、以降は全 JSON 入力と同じ経路で計算する。毎ステップの `parse_timestep_data` を配列参照に置き換えるのは第2段とする（§6）。
- 出力（成果物）は、全 JSON 入力とビット単位で一致すること。

## 2. 有効化

| 環境変数 | 値 | 既定 |
|---|---|---|
| `VTSIMNX_INPUT_SERIES` | `json` / `binary` | `json` |

不正な値は `json` に戻す（他の設定値と同じく、動く経路へ倒す）。`binary` は次とも組み合わせられる。

- `VTSIMNX_INPUT_CACHE`: slim JSON（系列の sha256 を含む）のハッシュをキャッシュ名にし、系列を `<digest>.series.f64.bin` に置く。系列ファイルを JSON より先に置く。TTL 掃除で系列だけが消えた場合は、次回に書き直す。
- `VTSIMNX_KEEP_RUN_FILES`: 系列ファイルも残す。残さない場合は入力 JSON と一緒に消す。
- 失敗時の replay: `replay/input.series.f64.bin.gz` と `replay.json` の `input_series_sha256` を保存する。`engine/tools/replay_failure.py` は系列のハッシュも照合してから実行する。

## 3. 形式（version 1）

### 3.1 JSON 側

時系列を置き換えた位置に `{"$series": k}` を置き、トップレベルに `input_series` を足す。

```json
{
  "nodes": [{"key": "外部", "t": {"$series": 0}, "...": "..."}],
  "input_series": {
    "format": "vtsimnx.input_series",
    "version": 1,
    "dtype": "float64",
    "byte_order": "little",
    "values": 3022200,
    "sha256": "<系列ファイル全体の sha256>",
    "arrays": [[0, 8760], [8760, 8760], "..."]
  }
}
```

| キー | 意味 |
|---|---|
| `format` / `version` | 形式名と版。ソルバは `version` 1 以外を拒否する |
| `dtype` / `byte_order` | `float64` / `little` 固定 |
| `values` | 系列ファイルの float64 の個数。ファイルサイズは `8 × values` バイトでなければならない |
| `arrays` | `k` 番目の配列の `[offset, length]`（単位は値の個数） |
| `sha256` | 記録用。ソルバは照合しない（replay とキャッシュがハッシュを持つ） |
| `file`（任意） | 系列ファイル名。省略時は `<入力 JSON の stem>.series.f64.bin`。入力 JSON と同じディレクトリのファイル名だけを許す |

### 3.2 置き換える配列

`engine/app/solver_input_series.py` の `SERIES_FIELDS` に並べた、ソルバが `readScalarOrSeries` で読むフィールドだけを対象にする。

| 区分 | フィールド |
|---|---|
| `nodes` | `p`, `t`, `x`, `c`, `beta`, `w`, `pre_temp`, `pre_rh` |
| `ventilation_branches` | `vol`, `humidity_generation`, `dust_generation` |
| `thermal_branches` | `heat_generation` |

次の配列は JSON に残す。全 JSON 入力でソルバがエラーにする入力は、エラーの内容を変えないためにそのまま渡す。

- 16 点未満（JSON のほうが小さい）
- bool、数値以外、非有限値（NaN・±Inf）を含む
- 絶対値が 2⁵³ 以上の整数を含む（float64 で丸まる）

内容が同じ配列は 1 本にまとめる。標準住宅では 402 か所を 345 本にまとめた。

### 3.3 値が一致する根拠

- Python の `float` はもともと float64 なので、そのバイト列を書けば、JSON 経由（`repr` → `strtod`）と同じ値になる。
- JSON の整数は、ソルバが double として読む。2⁵³ 未満の整数は float64 で正確に表せるので、変換の順序によらず同じ値になる。
- C++ は読み込み直後にプレースホルダを `json` の数値配列へ戻すので、以降の計算経路は全 JSON 入力と同じである。

## 4. ソルバ側

`engine/solver/parser/input_series.{h,cpp}` の `input_series::resolve` が、入力 JSON の parse 直後に系列を読み込んで展開する。

- `format`・`version`・`dtype`・`byte_order`・ファイルサイズ・`arrays` の範囲・プレースホルダの添字を検査し、不正なら `load_input` のエラー（`status: error`）にする。
- `input_series` が無い入力でプレースホルダが残っている場合もエラーにする。
- 出力 JSON に `input_series` の要約（`format`, `version`, `values`, `sha256`, 配列数）を添え、`timings` に `load_input_series` を足す。全 JSON 入力の出力は変わらない。
- `input_length` は slim JSON の長さになる。

## 5. 計測（標準住宅・年間 8760 時間）

Intel Xeon Platinum 8488C、Release ビルド。Python の書き出しは 3 回の最小値。ソルバは各 1 回。

| 項目 | 全 JSON | binary |
|---|---|---|
| 入力 JSON | 46.8 MB | 1.50 MB |
| 系列ファイル | — | 24.2 MB（3,022,200 値） |
| Python 書き出し | 2.07 s | 0.20 s |
| ソルバ `load_input` | 510 ms | 73 ms（うち `load_input_series` 51 ms） |
| ソルバ `runSimulationLoop` | 10.8 s | 10.5 s |
| 成果物 28 ファイル | — | 全 JSON 入力とバイト一致 |

- 入力側は、書き出しと読み込みを合わせて約 2.3 s 短くなった。
- `runSimulationLoop` の差は、同じ計算経路なので測定のばらつきとみなす。毎ステップの `parse_timestep_data`（Issue 記載で計 1.3 s）は第1段では減らない。
- 再計測: `PYTHONPATH=<repo> python3 engine/tools/measure_input_series.py --out <json>`

## 6. 検証

- C++: `test_input_series`（形式の検査、-0.0 などを含むビット一致、読み込みエラーの報告、換気＋熱とエアコンの 2 ケースで全 JSON 入力との成果物一致）
- Python: `tests_py/test_solver_input_series.py`（分割と復元の往復、JSON に残す配列、設定、`run_solver` のキャッシュ・掃除・replay、標準住宅 48 時間の成果物一致）
- 年間 8760 時間の成果物一致（§5）

## 7. 残りの作業（第2段以降）

- ソルバの毎ステップ処理を、JSON からの取り出しではなく配列の参照にする（`parse_timestep_data` の 1.3 s）。プレースホルダを JSON 配列に戻さず、配列を直接持つ形に変える。
- 既定を `binary` にするかの判断。builder・ソルバ・manifest の版管理と合わせて決める。
- 入力 JSON を直接読む他のツールの対応。現状は `python -m app.solver_input_series expand` で全 JSON に戻せる。
- API で利用者から系列をバイナリで受け取る経路（本段は API とソルバの間だけ）。
