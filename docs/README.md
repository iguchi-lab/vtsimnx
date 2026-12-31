# ドキュメント案内

## 学生向けの読み順

1. [一室で学ぶ7問](principles/room_workshop.md)で、熱収支から室温・暖房負荷を求める。
2. [計算原理の全体図](principles/README.md)から、疑問が残った章を読む。
3. [数理教材](../tutorials/math_solver/README.md)で式を動かし、[実行ガイド](local_execution.md)で製品の出力を確かめる。

入力の可否や計算条件は[規範仕様](specification/README.md)、特定の版での試験結果は[検証記録](records/README.md)を参照する。

## 計算方法を知りたいとき

開発者向け　[計算方法の設計思想と採用経緯](principles/design_decisions.md)

|知りたいこと|読む順番|
|---|---|
|室温と暖房負荷はどう決まるか|[一室の熱収支](principles/00.md) → [一時刻の計算](principles/01.md)|
|なぜ偏微分するのか|[700 Wの例を行列にする](principles/09.md) → [壁温を消去する](principles/10.md)|
|設定温度に届かないのは計算エラーか|[能力制約](principles/11.md) → [収束判定と自動切替](principles/12.md)|
|手元で数値を確かめたい|[入力例を使った手計算](calculation_guide.md) → [枝ごとに行列を組み立てる教材09](../tutorials/math_solver/09_branch_matrix.ipynb)|

## 仕様・検証・使い方

[回路網の枝と縮約PTX・空調ヤコビアン](math/branch_ptx_jacobian.md) と [独立数値微分による検証記録](records/branch_ptx_audit.md)（v2.8.2）

[**vtsimNX計算原理・全体解説**](principles/README.md)　全体図から物理モデル、連成求解、受理検査、年間検証へ順番に進めます。

[ローカル実行と結果の読み出し](local_execution.md) ・ [AIへの依頼](ai_authoring.md) ・ [HTTPクライアント](builder_input_quickstart.md) ・ [物理モデルと数値解法の読み方](calculation_guide.md)

**安定版 v2.8.3／開発版 main**　旧版から移る場合は[変更点と移行](releases/v2.8.3.md)を、main を使う場合は[次回リリースの変更点](releases/unreleased.md)も読んでください。技術解説書 v3.5 は改訂時点の資料です。空調制御と凝縮の現行条件は[規範仕様](specification/README.md)で確認してください。
技術解説書の[改訂原稿 v3.6案と章節別改訂一覧](technical-guide-revision-20261225/README.md)を追加しました。v2.4.0 と公開後 main `7751cfd352`（#763まで）を区別した固定時点の原稿です。公開済みの規範仕様を置き換えるものではありません。

文書は役割ごとに分かれています。上の層から読んでください。下の層は契約と根拠であり、最初の説明ではありません。

```text
1. 使い方      docs/                入力の意味、単位、機能ガイド、実行例
2. 規範仕様    docs/specification/  何を計算するか：式、規範、合否・受理の基準
3. 実装契約    engine/docs/         どう実装したか：関数、呼出順、ログ、テスト、HTTP API
   項目一覧    engine/docs/raw_config_fields.md  スキーマから自動生成
4. 解説・記録  math/                解き方の数学（Newton 法、PTX 行列など）
               PDF / records/       モデル解説と、当時の検証・点検記録
```

### 書き分けの約束

| 書くこと | 置き場所 | ほかの文書では |
|---|---|---|
| 入力キーの型・範囲・単位・既定・一行説明 | `engine/app/schemas/config.py` の `Field(description=...)`。表は [自動生成](../engine/docs/raw_config_fields.md) | 表を写さず、生成物へリンクする |
| 式、規範、合否・受理の基準 | [仕様書](specification/README.md) の該当章 | 要約は一文までにし、章・節へリンクする |
| 関数名、呼出順、内部の状態、ログ、テスト | [実装契約](../engine/docs/README.md) | 書かない |
| 使い方、入力例、読み方、注意点 | `docs/` の各ガイド | — |
| 数式の導出、解法の考え方、計算例 | [`math/`](math/README.md) | 書かずにリンクする。規範の式と条件は仕様書を優先する |
| ある時点の検証・点検 | [`records/`](records/README.md) | 現行の説明として引用しない |

仕様書は初稿です。まだ仕様書に移していない規範は、移すまで `engine/docs/` の記述が有効です。記述どうしが食い違う場合はコードが正しく、その記述の置き場所の文書を直します。現行ソフトウェアの版は `pyproject.toml` で確認してください。解説書 PDF の版番号は別です。

## 何をしたいか

| 目的 | 読む場所 |
|---|---|
| 入力 JSON の意味を理解し、組み立てる | [入力JSONの組み立て](ai_input_guide.md) |
| GitHub の URL を AI に渡してモデルを作らせる | [モデル作成を AI に頼むとき](ai_authoring.md) |
| Python から最小計算を動かす | [クイックスタート](builder_input_quickstart.md) → [examples](../examples/README.md) |
| 換気・熱・湿気・空調を例題で学ぶ | [18教材のチュートリアル](../tutorials/README.md) |
| 標準住宅を計算する | [標準住宅の計算例](vs_simheat_example.md) |
| キーと単位を確認する | [項目一覧（自動生成）](../engine/docs/raw_config_fields.md) / [ノード／枝の早見表](node_branch_schema.md) / [単位](units.md) |
| 壁・空調・換気などを足す | 下の機能ガイド |
| 項目の定義を厳密に確認する | [項目一覧（自動生成）](../engine/docs/raw_config_fields.md) / [builder の展開規則](../engine/docs/builder_json.md) |
| 未収束の原因を調べ、保存した入力を再実行する | [収束診断手順](../engine/docs/convergence_diagnostics.md) |
| HTTP の要求と応答を確認する | [API 契約](../engine/docs/api_reference.md) |
| 式と計算手順の規範を読む | [仕様書](specification/README.md) |
| Newton 法、LM 法、PTX 行列、混合相補性問題を理解する | [数値解法の数学](math/README.md) |
| 行列や微分のおさらいから、解法の説明を読む | [数学の準備](math/00_basics.md) |
| モデルの解説を通読する | [改訂原稿 v3.6案・章節別一覧](technical-guide-revision-20261225/README.md) / [旧 v3.5（PDF）](vtsimnx_calculation_model_and_implementation_flow_ja_v3.5.pdf) |

## 最短の読み順

1. [入力JSONの組み立て](ai_input_guide.md) — 室・枝・単位・検査（AI に作らせるときは [指令](ai_authoring.md)）
2. [クイックスタート](builder_input_quickstart.md) — `vt.run_calc` の最小コード
3. [ノード／枝の早見表](node_branch_schema.md) — キー一覧
4. 必要になった機能だけ、下のガイドへ

機械可読な型は `RawSimConfig` から生成できます。APIでは `GET /openapi.json`、ローカルでは [AI向け入口](ai_authoring.md#5-apiなしでモデルを検査実行する) の手順を使用します。本計算前に同じ検査・展開処理を実行してください。

## 機能ガイド

必要なものだけ読んでください。

| ガイド | 内容 |
|---|---|
| [`solar_usage.md`](solar_usage.md) | 日射取得 |
| [`surface_usage.md`](surface_usage.md) | `surfaces` の組み立て |
| [`response_factor_method.md`](archive/response_factor_method.md) | 旧版の応答係数法・CTF（廃止） |
| [`aircon.md`](aircon.md) | 空調の接続・制御モード（温度優先・湿度優先・温湿度満足・`ideal_room_load`）・潜熱・`pre_rh`・電力 |
| [`duct_central_airflow_control.md`](duct_central_airflow_control.md) | 全館空調の風量と最低能力 |
| [`heat_recovery_vent.md`](heat_recovery_vent.md) | 熱交換換気 |
| [`envelope_rating.md`](envelope_rating.md) | 外皮性能（UA・ηAC・ηAH）と窓の仕様 |
| [`room_ac_catalog.md`](room_ac_catalog.md) / [`duct_central_catalog.md`](duct_central_catalog.md) / [`erv_catalog.md`](erv_catalog.md) | 匿名化した機器仕様（ルームエアコン・全館空調・熱交換換気） |
| [`schedule_usage.md`](schedule_usage.md) | 8760 スケジュール |
| [`archenv_comfort_nocturnal_wind_usage.md`](archenv_comfort_nocturnal_wind_usage.md) | 風圧・夜間放射・地盤・PMV |
| [`vs_simheat_example.md`](vs_simheat_example.md) | 標準住宅の計算例の一覧、基本ケース（AC4台）の組み立て、SimHeat との比較、単室 ideal_room_load |
| [`building_environment_engineering_basics.md`](building_environment_engineering_basics.md) | 建築環境の背景 |

## 方針

| 文書 | 内容 |
|---|---|
| [`public_api.md`](public_api.md) | 公開 Python API の安定性 |
| [`units.md`](units.md) | 単位の正本 |
| [`validation_strategy.md`](validation_strategy.md) | 検証の範囲と限界 |
| [`release_policy.md`](release_policy.md) | バージョンとリリース |

## 実装契約（必要なときだけ）

使い方のガイドで足りない項目・挙動の正本です。最初の読み物ではありません。

| 用途 | 正本 |
|---|---|
| HTTP API | [`../engine/docs/api_reference.md`](../engine/docs/api_reference.md) |
| builder 入力の全フィールド | [`../engine/docs/raw_config_fields.md`](../engine/docs/raw_config_fields.md)（自動生成）/ 展開規則は [`builder_json.md`](../engine/docs/builder_json.md) |
| 計算の順序 | [`../engine/docs/simulation_overview.md`](../engine/docs/simulation_overview.md) |
| 圧力・温度・湿度の解き方の選択 | [`../engine/docs/auto_hvac.md`](../engine/docs/auto_hvac.md) |
| 環境変数 | [サーバー](../engine/docs/env_vars.md) / [ソルバ](../engine/docs/solver_env_vars.md) |
| 空調制御 | [`../engine/docs/aircon_control.md`](../engine/docs/aircon_control.md) |
| 湿気回路 | [`../engine/docs/moisture_network_phase1.md`](../engine/docs/moisture_network_phase1.md) |
| 実装仕様の索引 | [`../engine/docs/README.md`](../engine/docs/README.md) |

## 規範仕様・解説書・記録

- 仕様本文: [`specification/README.md`](specification/README.md)。章立ての契約であり、チュートリアルではありません。
- 技術解説書の改訂原稿 v3.6案: [案内・版別範囲・章節別一覧](technical-guide-revision-20261225/README.md)。Word原稿35ページと改訂一覧39項目をDOCX/PDFで収録。PTX/PT/逐次法、空調制御、室内・表面凝縮、HRV凝縮、最終収支受理を反映しています。本文は `7751cfd352` までを対象とし、それ以降のmainの変更を含みません。
- 技術解説書 v3.5: [PDF](vtsimnx_calculation_model_and_implementation_flow_ja_v3.5.pdf) / [DOCX](vtsimnx_calculation_model_and_implementation_flow_ja_v3.5.docx)。2026-12-12 の main（v1.11.0、commit `7441546`）時点の説明です。規範の詳細は仕様書（0.4）が正です。第1章に既存の計算手法（VentSim、CONTAM、NETS、SMASH、SimHeat、EESLISM、HASP・BEST・BEST-H、THERB for HAM、WEBプログラム、基整促E7・E17、電中研モデル、TRNSYS、ESP-r、EnergyPlus）との関係を記載しています。文書版とソフトウェア版は別です。旧版 PDF/DOCX は [Release `technical-guides-archive`](https://github.com/iguchi-lab/vtsimnx/releases/tag/technical-guides-archive) にあり、案内は [`archive/`](archive/README.md) です。
- 変更・検証と文書点検の記録: [`records/`](records/README.md)。ある時点の記録であり、現行の説明ではありません。

## 関連

- リポジトリ入口: [`../README.md`](../README.md)
- engine の起動: [`../engine/README.md`](../engine/README.md) / [`../engine/RUN_FASTAPI.md`](../engine/RUN_FASTAPI.md)

