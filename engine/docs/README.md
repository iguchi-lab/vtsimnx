# engine 実装契約

ここは FastAPI / builder / C++ solver の**実装の説明**です。どう実装したか（関数、呼出順、内部の状態、ログ、テスト、HTTP API）を書きます。式・規範・合否の基準は [仕様書](../../docs/specification/README.md)、入力の意味や使い方は [`../../docs/README.md`](../../docs/README.md) です（[書き分けの約束](../../docs/README.md#書き分けの約束)）。仕様書へまだ移していない規範は、移すまでここの記述が有効です。

入力キーの型・範囲・単位・説明は [`raw_config_fields.md`](raw_config_fields.md)（`scripts/gen_raw_config_reference.py` がスキーマから自動生成）です。

このディレクトリ内の相対パス `docs/foo.md` は **本ディレクトリ**（`engine/docs/`）を指します。利用者向け文書は `../../docs/foo.md` です。

## まず読む（実装を追うとき）

| 順序 | 文書 | 内容 |
|---|---|---|
| 1 | [`raw_config_fields.md`](raw_config_fields.md) / [`builder_json.md`](builder_json.md) | raw 入力の項目一覧（自動生成）と展開規則 |
| 2 | [`api_reference.md`](api_reference.md) | HTTP（`/validate`・`/build`・`/runs`） |
| 3 | [`simulation_overview.md`](simulation_overview.md) | builder → solver の計算順 |
| 4 | [`simulation_loops.md`](simulation_loops.md) | 外側／内側／空調ループの図 |
| 5 | [`auto_hvac.md`](auto_hvac.md) | 圧力・温度・湿度の同時求解と、逐次法への切替 |
| 6 | [数値解法の数学](../../docs/math/README.md) | Newton 法、LM 法、PTX 行列、混合相補性問題、線形方程式 |
| 7 | [`pressure_solve_pipeline.md`](pressure_solve_pipeline.md) | 換気圧力の試行順（通常 → fallback → 開口再試行 → 風圧継続） |

物理の背景から入る場合は [建築環境工学の基礎](../../docs/building_environment_engineering_basics.md)、改修時の符号・単位の注意は [`physics_math_notes.md`](physics_math_notes.md) です。

単位の正本は利用者向けの [`../../docs/units.md`](../../docs/units.md) です。

## 入力と API

| 文書 | 役割 |
|---|---|
| [`raw_config_fields.md`](raw_config_fields.md) | raw 入力の項目一覧（自動生成。手で直さない） |
| [`builder_json.md`](builder_json.md) | builder の展開規則と注意点 |
| [`api_reference.md`](api_reference.md) | エンドポイント契約 |
| [`solver_logging.md`](solver_logging.md) | solver.log の用語 |
| [`constants_and_spec.md`](constants_and_spec.md) | 定数・材料テーブル |
| [`env_vars.md`](env_vars.md) | サーバーの環境変数 |
| [`solver_env_vars.md`](solver_env_vars.md) | ソルバの環境変数と計算条件の記録 |
| [`server_dependencies.md`](server_dependencies.md) | OS・apt・Python の依存の固定 |
| [`convergence_diagnostics.md`](convergence_diagnostics.md) | 未収束の調べ方と入力の再実行 |

## 換気・圧力

| 文書 | 役割 |
|---|---|
| [`pressure_solve_pipeline.md`](pressure_solve_pipeline.md) | 圧力ソルバの試行地図 |
| [`../../docs/specification/07_ventilation.md`](../../docs/specification/07_ventilation.md) | 流量式・合否の規範 |

## 熱・湿気

| 文書 | 役割 |
|---|---|
| [仕様 第八章](../../docs/specification/08_thermal.md) | 壁の展開（RC）の規範 |
| [`moisture_network_phase1.md`](moisture_network_phase1.md) | 湿気回路網 Phase1 |
| [`physics_math_notes.md`](physics_math_notes.md) | 符号・離散化の注意 |

## 空調・熱交換換気

エアコンの吸込・吹出と、温度制御対象（`set`）は分けられます（遠隔 set）。詳細は [`aircon_control.md`](aircon_control.md) 冒頭。

| 文書 | 役割 |
|---|---|
| [`aircon_control.md`](aircon_control.md) | 空調制御の考え方・手順・`ac_spec` キー |
| [`hvac_constraints.md`](hvac_constraints.md) | 能力上限、ファンの動作点、除湿・再熱、凝縮の解き方と、機能ごとの既定値 |
| [`acmodel_overview.md`](acmodel_overview.md) | COP / 電力 |
| [`aircon_constraint_profile.md`](aircon_constraint_profile.md) | 空調の再計算の計測方法と、発停の判定・確定の順序 |
| [`duct_central_model_validation.md`](duct_central_model_validation.md) | DUCT_CENTRAL の検証観点 |
| [`builder_json.md`](builder_json.md) §11.0 | `heat_recovery_vent` 入力 |
| [`../../docs/heat_recovery_vent.md`](../../docs/heat_recovery_vent.md) | 熱交換換気の利用者ガイド |

高速化などの検証記録は [`docs/records/`](../../docs/records/README.md) にあります。

## 仕様の保守

[仕様・実装・テスト対応表](specification_traceability.md) に、参照先、テスト範囲、文書の直し方をまとめています。仕様、現行の実装説明、制約、将来案を混ぜないでください。

## テスト・内部メモ

| 文書 | 役割 |
|---|---|
| [`cpp_test_catalog.md`](cpp_test_catalog.md) | C++ テスト観点 |
| [`../tests_py/README.md`](../tests_py/README.md) | Python テスト |
| [`internal/`](internal/README.md) | 公開しない作業メモ |

起動: [`../RUN_FASTAPI.md`](../RUN_FASTAPI.md)　開発: [`../CONTRIBUTING.md`](../CONTRIBUTING.md)　リポジトリ入口: [`../../README.md`](../../README.md)

ビルドの目安: `cmake --build build-solver --parallel "$(nproc)"`（cwd: `engine/`）、`ctest --test-dir build-solver --output-on-failure`。
