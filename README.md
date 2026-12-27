# vtsimnx

[![CI](https://github.com/iguchi-lab/vtsimnx/actions/workflows/ci.yml/badge.svg)](https://github.com/iguchi-lab/vtsimnx/actions/workflows/ci.yml)

建築環境工学（熱・換気・湿気）を対象とした、研究/開発向けシミュレーション基盤です。  
Python クライアントで入力を構築し、HTTP engine で計算を実行する構成を提供します。

このリポジトリは **monorepo** です。  
`vtsimnx/`（Pythonライブラリ）と `engine/`（FastAPI+solver）を同じリポジトリで保守します。
APIサーバー実装の正本は `engine/` です。

研究条件を比較する際は、全ケースでソルバの版と設定を揃えてください。

最新リリース: [GitHub Releases](https://github.com/iguchi-lab/vtsimnx/releases/latest)

最新安定版は [v2.6.0（空調の発停・能力制約のMCP化と複数室の連成求解）](docs/releases/v2.6.0.md) です。v2.5.0 からの更新では、空調の制御境界付近で計算結果が変わる場合があります。v2.0.0 で、v1.11.0 から入力の互換性が変わっています（[移行の注意](docs/releases/v2.0.0.md#移行の注意)）。

個別空調の複数台同時能力制限と、全館空調のファン速度の連成求解に対応しました。入力時系列の共有と複数条件の並列実行も利用できます。[変更点と検証結果](docs/releases/v2.6.0.md)を参照してください。

バージョン正本は `pyproject.toml`（API / `get_version()` / tag が参照）。運用: `docs/release_policy.md`  
公開 API の安定性: `docs/public_api.md`　単位系: `docs/units.md`

## 何ができるか

- `vt.run_calc(...)` を使った回路網計算の実行（engine `/runs` ポーリング、互換で `/run` も可）
- `vt.run_many(...)` による複数条件の並列計算（experimental。[公開 API](docs/public_api.md#複数の条件を並列に計算するrun_many)）
- `surfaces` / `aircon` / `heat_source` を含む入力JSONの組み立て
- **エアコン未設置空間の温度制御**（`set` と `in`/`out` を分離。例: 階間設置で LDK を制御）
- [温度優先・湿度優先・温湿度満足の制御](docs/aircon.md)（理想冷却除湿、過冷却制限、再熱と未達量の評価）
- [暖房と冷房の設定温度を分けた通年の自動運転](docs/aircon.md#暖房冷房の設定温度を分ける通年-auto)
- artifact（結果ファイル、ログ、スキーマ）取得と比較評価
- 日射/夜間放射/地盤温度/スケジュール等の補助計算

## 構成図

```text
Python Client (vtsimnx/)
  -> input_data (dict/json)
  -> POST /validate, /build（任意）
  -> POST /runs
HTTP Engine (engine/)
  -> builder（展開・検証）
  -> C++ solver
  -> artifacts
```

## 3つの開始方法

### 1) 入力の書き方を読む

- 文書の層と読み順: [`docs/README.md`](docs/README.md)
- 入力の意味: [`docs/ai_input_guide.md`](docs/ai_input_guide.md)
- AI にモデル作成を頼むとき: [`docs/ai_authoring.md`](docs/ai_authoring.md)
- 実行コード: [`docs/builder_input_quickstart.md`](docs/builder_input_quickstart.md)

### 2) ローカルで engine を起動する

ソルバは Release でビルドし、並列数は手元の CPU 数に合わせます。

```bash
cd engine
cmake -S solver -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel "$(nproc)" --target vtsimnx_solver
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
curl -sS http://127.0.0.1:8000/ping
```

実行ファイルは `engine/build/vtsimnx_solver` に出ます。詳細: `engine/RUN_FASTAPI.md`

### 3) サンプルを動かす

[計算チュートリアル](tutorials/README.md): 操作・モデル構築編の18教材で換気・熱・湿気・空気質・空調を学べます。[数理・ソルバー編](tutorials/math_solver/README.md)では、数学の準備から時間積分まで全8教材で、感度行列・Jacobian・反復過程・収束性を確認できます。 [Google Colabでの全72セルの検証記録](tutorials/math_solver/README.md#検証と適用範囲)

```bash
python examples/run_calc_minimal.py
```

**標準住宅の基本ケース（AC4台）**: LD・寝室・子供室1・子供室2に各1台。
部品は `import vtsimnx as vt` のあと `vt.standard_house` から選びます。HASP 形式の気象ファイルを用意して実行します。

```bash
python examples/vs_simheat_sample.py /path/to/weather.has --run --results results_ac4
```

全館空調の例、基礎断熱の等級比較、外皮性能の計算は [標準住宅の計算例](docs/vs_simheat_example.md) にまとめています。

サンプル一覧: `examples/README.md`

## ドキュメント

文書は4層です。上から読んでください。詳細な案内は [`docs/README.md`](docs/README.md) です。

| 層 | 場所 | 用途 |
|---|---|---|
| 使い方 | [`docs/`](docs/README.md) | 入力の意味、単位、機能ガイド |
| 実装契約 | [`engine/docs/`](engine/docs/README.md) | フィールド正本、HTTP、計算ループ |
| 規範仕様 | [`docs/specification/`](docs/specification/README.md) | 章立ての仕様本文 |
| 解説・記録 | [数値解法の数学](docs/math/README.md)、[技術解説書 v3.5](docs/vtsimnx_calculation_model_and_implementation_flow_ja_v3.5.pdf)、[検証記録](docs/records/README.md) | 解き方の数学、モデル解説、検証と点検の記録 |

入力 JSON の入口: [`docs/ai_input_guide.md`](docs/ai_input_guide.md)  
AI への指令: [`docs/ai_authoring.md`](docs/ai_authoring.md)  
単位: [`docs/units.md`](docs/units.md)　公開 API: [`docs/public_api.md`](docs/public_api.md)

## CI（公開チェック）

`main` push / PR ごとに GitHub Actions で以下を自動実行します。

| ジョブ | 内容 |
|---|---|
| `lint` | `ruff` + `mypy`（Python 3.11） |
| `python-client` | `pytest vtsimnx/tests`（Python **3.10〜3.13**） |
| `engine-python` | C++ solver ビルド + `pytest engine/tests_py`（physics/perf 除外） |
| `physics-regression` | physics marker のベースライン回帰（Python 3.11） |
| `perf-history` | 性能ベンチ（LU/空調回数で合否、壁時計は警告, Python 3.11） |
| `cpp-solver` | CMake ビルド + CTest |
| `compare-results` | PR の前後のソルバで計算結果を比べ、違いを PR のコメントに出す（C++ を変えた PR だけ）。計算できなくなったものがあれば失敗。結果の違いは合否にしない |
| `cpp-sanitizers` | メモリ異常・未定義動作の検査つき CTest。PR では C++ か CI の設定を変えたときだけ |
| `cpp-focus-coverage` | 圧力フォールバック / 空調能力 / LU fallback の行カバレッジ計測。`main` への push 時（PR では計測の手順を変えたときだけ） |
| `package` | wheel ビルド → クリーン環境へ install → import 確認（Python 3.11） |
| `example` | uvicorn 起動 + `examples/run_calc_minimal.py`（Python 3.11） |

C++ のコンパイル結果は ccache で次回の実行に引き継ぎます。

対応 Python: **3.10 以上**（`pyproject.toml` の `requires-python`）。lint / package / example は主要版 3.11 固定。

ワークフロー定義: [`.github/workflows/ci.yml`](.github/workflows/ci.yml)。東京の年間比較は [`tokyo-paired.yml`](.github/workflows/tokyo-paired.yml) を手動で起動します（年間計算に影響する一部の PR では自動）。

## 検証と保証範囲

本プロジェクトは研究用途のため、検証方針と既知の限界を公開しています。  
何を保証し、何を未保証としているかは `docs/validation_strategy.md` を参照してください。

## リポジトリ構成

- `vtsimnx/`: Python client ライブラリ
- `engine/`: FastAPI + builder + C++ solver
- `examples/`: 実行サンプル
- `docs/`: 利用者向けドキュメント
- `engine/docs/`: engine 実装仕様ドキュメント

## License / Disclaimer

- ライセンス: MIT (`LICENSE`)
- 本ソフトウェアは研究・開発目的で提供され、結果の正確性・完全性・特定目的適合性は保証されません。
- 運用利用前の入力条件・仮定・出力結果の妥当性確認は利用者の責任で実施してください。

住宅の外皮性能（UA・ηAC・ηAH）の入力例と計算条件は[外皮性能の計算](docs/envelope_rating.md)にまとめています。
