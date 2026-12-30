# vtsimnx

[![CI](https://github.com/iguchi-lab/vtsimnx/actions/workflows/ci.yml/badge.svg)](https://github.com/iguchi-lab/vtsimnx/actions/workflows/ci.yml)

建物の換気・熱・湿気・空気質と空調設備の運転を計算する、研究・開発向けのシミュレーションソフトです。室温・相対湿度・換気量・空調負荷・消費電力量などを時系列で比較できます。

**建築環境工学を学ぶ方へ**　[一室の熱収支](docs/principles/00.md)から始め、[暖房700 Wで足りるかを手計算する7問](docs/principles/room_workshop.md)で、換気・蓄熱・制御を一つずつ加えてみましょう。

[**vtsimNX計算原理・全体解説**](docs/principles/README.md)　[一時刻の流れ](docs/principles/01.md)・[物理量の依存関係図](docs/principles/08.md)・[Jacobianのブロック構成図](docs/principles/09.md)から、各章の仕様・ソースコード・Colab教材へ進めます。

**手元のPCや計算用の仮想マシンで、APIサーバーを立てずに計算できます。** AIにモデル作成から実行・結果確認まで依頼する場合も、端末を操作できる実行環境なら同じ手順を使えます。

## どこで計算するか

| 目的 | 用意するもの | 最初に読むページ |
|---|---|---|
| PC・研究室の計算機・クラウドで一件ずつ計算する | PythonのビルダーとC++ソルバ | [下の一室の例](#一室をローカルで計算する) |
| AIに条件を伝え、入力作成・実行・比較を依頼する | ファイルと端末を扱える環境、または利用できる計算サーバー | [AIへの依頼例](docs/ai_authoring.md) |
| 展開済みのモデルを別の計算機で実行する | 互換性のあるC++実行ファイルと計算用入力 | [ソルバ単体の実行](docs/local_execution.md#展開済みの入力を別の計算機で実行する) |
| 複数の利用者やノートブックから共通のサーバーに計算を依頼する | Pythonクライアントと稼働中のHTTP API | [APIでの実行](docs/builder_input_quickstart.md) |

## 一室をローカルで計算する

以下は Linux の例です。Git、Python 3.10以上（venv・pip）、C++17コンパイラ、CMake、make、Eigen 3 の開発用ファイルを用意します。[環境構築の詳細と結果の読み方](docs/local_execution.md)

```bash
git clone https://github.com/iguchi-lab/vtsimnx.git
cd vtsimnx
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[local]"
cmake -S engine/solver -B engine/build -DCMAKE_BUILD_TYPE=Release -DVTSIMNX_BUILD_CPP_TESTS=OFF
cmake --build engine/build --parallel 2 --target vtsimnx_solver
export PYTHONPATH="$PWD/engine${PYTHONPATH:+:$PYTHONPATH}"
python -m app.cli examples/ai_input/minimal_room.json --validate-only --unknown-keys error
python -m app.cli examples/ai_input/minimal_room.json --quiet --output result.json
python -c 'import json; r=json.load(open("result.json"))["result"]; print(r["status"], r["artifact_dir"])'
```

[一室の入力](examples/ai_input/minimal_room.json)では外気温5℃、初期室温20℃で、暖房をせずに1時間ずつ2ステップ計算します。成功時は `ok` と結果フォルダ名が表示されます。室温は約7.15℃、5.31℃と外気温に近づきます。

`.[local]` はPython側の依存関係を導入します。ビルダーはソースの `engine/app/` にあり、ソルバは別途ビルドするか同じ版のバイナリを配置します。セットアップ後は、入力と必要なデータが手元にあればオフラインで実行できます。

## バージョンと再現性

安定版は [v2.8.2](docs/releases/v2.8.2.md) です。[リリース一覧](https://github.com/iguchi-lab/vtsimnx/releases) と [mainの未リリース変更](docs/releases/unreleased.md) を区別してください。このREADMEはmain向けです。研究条件の比較では `git rev-parse HEAD`、ソルバのビルド情報、気象・入力・設定を保存し、同じ版で計算します。

[現行の物理モデルと数値解法](docs/calculation_guide.md) ・ [単位](docs/units.md) ・ [公開API](docs/public_api.md) ・ [版管理](docs/release_policy.md) ・ [v2.0.0への移行](docs/releases/v2.0.0.md#移行の注意)

## 何ができるか

- `vt.run_calc(...)` を使った回路網計算の実行（engine `/runs` ポーリング、互換で `/run` も可）
- `vt.run_many(...)` による複数条件の並列計算（experimental。[公開 API](docs/public_api.md#複数の条件を並列に計算するrun_many)）
- `surfaces` / `aircon` / `heat_source` を含む入力JSONの組み立て
- **エアコン未設置空間の温度制御**（`set` と `in`/`out` を分離。例: 階間設置で LDK を制御）
- [温度優先・湿度優先・温湿度満足の制御](docs/aircon.md)（理想冷却除湿、過冷却制限、再熱と未達量の評価）
- [暖房と冷房の設定温度を分けた通年の自動運転](docs/aircon.md#暖房冷房の設定温度を分ける通年-auto)
- artifact（結果ファイル、ログ、スキーマ）取得と比較評価
- 日射/夜間放射/地盤温度/スケジュール等の補助計算

## HTTP APIで計算する

上のローカル環境にサーバー用の依存関係を追加します。リポジトリのルートから起動するときの例です。

```bash
python -m pip install ".[engine]"
python -m uvicorn app.main:app --app-dir engine --host 127.0.0.1 --port 8000
```

別の端末で同じディレクトリに移り、仮想環境を有効にして実行します。既設のサーバーを使う場合、クライアント側は `python -m pip install .` で準備し、接続先を変更します。

```bash
source .venv/bin/activate
python examples/run_calc_minimal.py --base-url http://127.0.0.1:8000
```

`vt.run_calc` はHTTP経由で計算を依頼します。サーバーの設定や運用は [FastAPIの手順](engine/RUN_FASTAPI.md) を参照してください。

## 教材と計算例

[計算チュートリアル](tutorials/README.md): 操作・モデル構築編の18教材で換気・熱・湿気・空気質・空調を学べます。[数理・ソルバー編](tutorials/math_solver/README.md)では、数学の準備から時間積分まで全8教材で、感度行列・Jacobian・反復過程・収束性を確認できます。 [Google Colabでの全72セルの検証記録](tutorials/math_solver/README.md#検証と適用範囲)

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
| 解説・記録 | [数値解法の数学](docs/math/README.md)、[技術解説書 v3.5（旧版）](docs/vtsimnx_calculation_model_and_implementation_flow_ja_v3.5.pdf)、[検証記録](docs/records/README.md) | 解き方の数学、モデル解説、検証と点検の記録 |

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

[SimHeatとの年間ベンチマーク](docs/records/simheat_951.md)では、東京・断熱等級4〜7の自然室温と暖冷房負荷を比較し、子供室南窓の日影を独立に検証しています。

本プロジェクトは研究用途のため、検証方針と既知の限界を公開しています。  
何を保証し、何を未保証としているかは `docs/validation_strategy.md` を参照してください。

## リポジトリ構成

- `vtsimnx/`: Python client ライブラリ
- `engine/`: ビルダー・ローカルCLI・C++ソルバ・HTTPサービス
- `examples/`: 実行サンプル
- `docs/`: 利用者向けドキュメント
- `engine/docs/`: engine 実装仕様ドキュメント

## License / Disclaimer

- ライセンス: MIT (`LICENSE`)
- 本ソフトウェアは研究・開発目的で提供され、結果の正確性・完全性・特定目的適合性は保証されません。
- 運用利用前の入力条件・仮定・出力結果の妥当性確認は利用者の責任で実施してください。

住宅の外皮性能（UA・ηAC・ηAH）の入力例と計算条件は[外皮性能の計算](docs/envelope_rating.md)にまとめています。

### 標準住宅の人体発熱

標準住宅では `**house.internal_gains()` で当該時刻の室温から顕熱・潜熱を決めます。24 ℃固定の比較には `**house.internal_gains(fixed=True)` を使います。[入力例と物理式](engine/docs/occupant_heat.md)を参照してください。
