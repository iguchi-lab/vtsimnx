# リファクタ台帳の履歴（2026-12-29）

main c86a9405 時点の台帳を履歴として保存。以下は各改修時点の記述であり、現行の仕様・作業計画ではない。現行の台帳は [こちら](../../engine/docs/internal/refactoring_backlog.md)。

最終更新　2026-12-29

## 現在の優先事項

- 比較設定は実行単位で固定。次の削減では保存済み入力の再生と標準の自動選択を区別する。
- 機器接続、壁の縮約と再構成、水分応答を分離。壁の分解は再構成まで保持し、水分応答は同じ試行の流量微分を参照する。
- 空調の探索状態は非 const の操作で更新する。機器キーと節点対応のキャッシュは計算状態に含めない。
- コイル入力定数とダクトの必須項目、ゼロ許容、送風時の適用、定格値の大小関係は Python から C++ に生成。
- 複雑度30超の既存関数は増加を防ぎ、混合受動圧力系の枝準備、基準圧力への接続確認、方程式構築は分離済み。

以下の過去の計測値は各改修時点の記録。現行の開発手順は [AGENTS.md](../../AGENTS.md) を参照。

進捗の正本は [GitHub Issue #35](https://github.com/iguchi-lab/vtsimnx/issues/35)。本書は設計時の受け入れ条件を残す。検証を伴う今回の変更は [改良記録](issue_improvements_2026-11-14.md) を参照。

2026-11-15追記: [圧力の疎行列化](pressure_sparse_blocks_2026-11-15.md) と
[反復中の風量式の列挙型化](flow_dispatch_2026-11-15.md) を実施。
後者は圧力残差・微分の種別判定が対象で、空調モードや全ての種別判定の移行完了を意味しない。

この台帳は、`engine/` と `vtsimnx/` の横断リファクタリングを実施順で管理するためのドキュメント。
「どこから着手すると効果が大きいか」を明確にし、AI実装時の受け入れ条件を揃える。

## 0. 方針

- 互換優先: 既存 API / 既存 `run_calc` の I/O 契約は維持する。
- 段階移行: 一度に大改修せず、小さく分割して計測・検証する。
- 可観測性先行: まず計測項目を揃えてから構造変更する。
- 二層運用前提: 将来の `remote` / `light` 分離を阻害しない分割を選ぶ。

## 1. High Priority（先に着手）

### H1. `engine/app/main.py` の責務分離 — **完了**

`routers/` と `services/simulation.py` に分離済み。テスト互換 re-export も撤去。

- 対象: `engine/app/main.py`
- 課題: ルーティング、実行パイプライン、artifact処理、エラー整形が同居。
- 方針:
  - `run` パイプラインを `services/simulation_service.py` へ切り出す。
  - artifact API を `routes/artifacts.py` へ分離する。
- 受け入れ条件:
  - `/run` `/artifacts/*` のレスポンス互換が維持される。
  - 既存テストが全通過する。

### H2. `engine/solver/simulation_runner.cpp` の連成ループ分割 — **完了**

- 対象: `engine/solver/simulation_runner.cpp`
- 実施:
  - `simulation_coupled_step.{h,cpp}`: `CoupledStepData` + `performCoupledStepCalculation`
  - `simulation_coupling_control.{h,cpp}`: 内側収束判定 (`evaluateInnerCoupling`) + ログ組み立て
  - 続き（可読化）: `simulation_timestep_result` / `simulation_aircon_iteration` /
    `simulation_inner_coupling` / `simulation_timestep_state` / `simulation_error` /
    `simulation_context` へ切り出し。反復上限を `maxCouplingIterations` と
    `maxAirconControlIterations` に分離（未指定時は `maxInnerIterations` 互換）
  - `simulation_runner.cpp` は外側オーケストレーション中心に整理
  - 外側空調未収束時は `simulation::ErrorCode::AirconMaxIterations` を throw
  - `InnerCouplingContext` / `AirconIterationContext` と `error_code`（snake_case）の solver→API 伝播
- 受け入れ条件:
  - 既存ケースで `solver.log` の収束結果が一致（文言差は許容範囲定義）。
  - 性能退行がない（`simulation_total` が +3% 以内）。

### H3. `CalcRunResult` のストア抽象化（remote/light の境界） — **完了**（#169）

- 対象: `vtsimnx/run_calc/run_calc.py`, `vtsimnx/artifacts/get_artifact_file.py`, `vtsimnx/artifacts/store.py`
- 実施:
  - `ArtifactStore` 抽象（`fetch_bytes`, `fetch_schema`, `list_keys`）を `vtsimnx/artifacts/store.py` に導入。
  - `HttpArtifactStore`（HTTP 取得・キャッシュ）と `LocalArtifactStore`（ローカルディスク）を分離実装。
  - `ArtifactClient` は `HttpArtifactStore` の別名として維持。`CalcRunResult` は内部で `ArtifactStore` を利用。
- 受け入れ条件:
  - 既存 `run_calc` の呼び出しコード変更不要。
  - remote モードで挙動互換、light モードを将来追加可能。

### H4. 熱ソルバのキャッシュ状態をコンテキスト化 — **完了**

- 対象: `engine/solver/core/thermal/*`
- 実施:
  - `DirectTSolverContext` に LU/トポロジ/KLU/統計/解再利用を集約
  - `defaultDirectTContext()` + `resetDirectTSolverContext()` で明示初期化/破棄
  - `solveTemperaturesLinearDirect(..., DirectTSolverContext&)` オーバーロードを追加
- 受け入れ条件:
  - `test_thermal_direct_cache` 系が通過。
  - 既存性能が維持される。

## 2. Medium Priority（次段）

### M1. `engine/app/builder/surfaces.py` の分割 — **完了**

- 実施: `surface_constants` / `surface_layers` / `surface_rc` / `surface_response` / `surface_solar` / `surface_radiation` に分割。`surfaces.py` は facade。

### M2. `solver_runner.py` の責務分離 — **完了**（#166）

- 実施: `solver_input_cache` / `solver_invocation` / `solver_artifacts` に分割。`solver_runner.py` は facade（`BASE_DIR` / `SOLVER_EXE` / `run_solver` 等の互換面を維持）。

### M2b. `validate.py` の対象別分割 — **完了**（#167）

- 実施: `validate_common` / `validate_sim` / `validate_nodes` / `validate_aircon` / `validate_branches`。`validate.py` は facade。

### M3. builder オプションの dataclass 化 — **完了**

- 実施: `engine/app/builder/build_options.py` の `BuildOptions.resolve()`。公開 `build_config*` シグネチャは維持。
- 追記: `surface_layer_method` / `response_method` は引数 `None` を未指定とし、明示 `"rc"` が JSON に負けない。`response_terms` は正の整数のみ。

## 3. Low Priority（余力時）

### L1. `VTSIMNX_*` 環境変数の集約 — **完了**（#165）

- 実施: `engine/app/settings.py` に `Settings` / `ENV_CATALOG` を集約。`python -m app.settings` で表出力。
- 文書: `engine/docs/env_vars.md`

### L1b. mypy `app.builder.*` 除外解除 — **完了**（#168）

- `pyproject.toml` の `ignore_errors` を外し、TypedDict / Optional 周りの型を修正。

### L2. テストのモック契約の明確化

- 対象: `engine/tests_py/test_main.py` など
- 方針: `TypeError` フォールバック依存を減らし、明示インターフェースで差し替える。

## 4. 二層運用への接続タスク（別トラック）

- `backend=remote|light` の切替導線を `run_calc` に導入（デフォルトは remote）。
- `pressureCalc=true` の light 実行は軽量解法（未収束時フォールバック）を設計。
- 受け入れ条件:
  - 既存 remote は完全互換。
  - light は限定機能でも失敗モードが明確。

## 5. 実施順（推奨）

1. H1（`main.py` 分離）
2. H3（`ArtifactStore` 抽象化）
3. H2（連成ループ分割）
4. H4（熱ソルバ文脈化）
5. M1/M2（builder・runner 分割）

## 6. 完了定義（共通）

- 既存回帰テスト通過（Python/C++）。
- `manifest.json` / `schema.json` / `solver.log` の契約互換。
- 代表ケースで `simulation_total` 性能退行が +3% 以内。


## 2026-12-19　空調制御の整理前の調査（[#422](https://github.com/iguchi-lab/vtsimnx/issues/422)）

計算基準は v2.3.0（008b412）。#428 でテストを追加した f54b0b8 を調査した。

### ①⑨　空調出力と例外

通常の時系列収集は顕熱・潜熱・再熱・室相対湿度・湿度未達・温度未達の6項目。
下記の温度2項目は通常の時系列、Python API、例題に呼出しがないが、C++ の公開メソッドから取得できるため維持する。
試験専用フラグによる分岐はない。外部の C++ 利用者までは調査できない。

|対象|実行回数|判断|
|---|---:|---|
|airconTemp の温度取得|2|停止機を含む機器順の確認に使用|
|inTemp の温度取得|3|共通吸込・吸込欠損の確認に使用|
|flow の取得|8|質量流量試験で処理風量を照合|
|calculateSignedProcessedHeat|5|移流と機器の顕熱を照合|
|例外時のゼロ代入|1|不正な室参照と後続機器の継続を #428 で検証|

aircon_controller.cpp のみを GCC の -O0 --coverage で計測し、aircon_power、aircon_mass_flow、
aircon_airflow、aircon_latent の4試験を実行。gcov -b で行48.46%（454行中）、
分岐の実行44.36%、各方向を少なくとも一度通過26.07%（798分岐中）。全試験の網羅率とは異なる。

solver 本体の catch (...) は以下の7か所。試験と同梱ライブラリを除外した。

- aircon_controller.cpp 1か所。対象機器自体の取得は try の外。室参照等の失敗は当該機器の値を0にする。未知キーは初期値0のまま。正常な停止と区別できないため、次の診断変更では呼出し元の時刻、機器キー、項目名、原因を記録する。警告・欠損値の導入は別PRとする。
- vtsimnx_app.cpp のログ設定と parser_utils.h のログ設定の計2か所は既定値1へ戻す。整数判定が異なるため単純に統合しない。
- vtsimnx_app.cpp の正常・異常出力の計2か所は補助情報 index の追記失敗を許容する。
- simulation_runner.cpp はモード復元・再試行棄却記録後、simulation_timestep_state.cpp は診断追記後に再送出する。各1か所を維持する。

### ②③⑩⑪　実験・互換経路の扱い

- 比較用の直接 Newton は維持。Picard と Anderson は選択できない。Woodbury は #461 で削除し、空調発停時の検証は通常の再因子分解で継続する。
- COUPLING の未指定は対象条件で自動選択、0は従来法。逐次法は基準解と不採用時の復帰に必要。sequential_hvac は機器負荷を揃えた比較用で、明示時の冷暖房能力制限には auto_hvac または newton_hvac を使う。
- ダクトの5設定は [環境変数表](../../engine/docs/solver_env_vars.md) に従う。solver_provenance.h は未指定を null、空文字と0は文字列で記録。再現時は未指定を明示OFFで置き換えない。最低速度再試行は湿り空気方式の低負荷冷房で運転点を再評価するために維持。診断は再試行と解法の採否を比較するために残す。
- registerModelForTesting の利用は tests_cpp の共通部品・風量・潜熱・電力試験に限定。モック登録の移管時にはキー順、再登録、質量流量と電力の照合を保つ。

### ⑫　品質検査の初期値

CI は C++ の -Wall -Wextra、CTest、ASan/UBSan、復帰・能力制限の限定カバレッジ、Python の Ruff・型検査・pytest、物理回帰と変更前後の比較を実行する。限定カバレッジは変更パスに依存する。

|対象|分岐数からの複雑度概算（最大候補）|深さ|複数ファイルで一致する10行窓|
|---|---|---|---:|
|solver の .cpp と .h 計171件|runInnerCoupling 234、parseSimulationConstants 198、runTimestepAttempt 122|dry_coupling.cpp の波括弧9段|47|
|vtsimnx、engine/app、examples の Python 127件|validate_aircon_node 55、lint_raw_config 48、validate_aircon_spec 45|solver_artifacts.py の制御構造8段|27|

テストと nlohmann を除外。Python はノートブック用の !pip を含む vs_simheat_sample.py を除外。
C++ は行頭から始まる関数定義を簡易抽出し、1に if、case、for、while、catch、論理積・論理和・三項演算子の数を加えた。
Python は AST の条件・ループ・例外節・内包表記・論理分岐を同様に加算。深さは言語間で比較しない。
空白を正規化し空行と # で始まる行を除いた連続10行を照合（C++ はコメント・文字列も除去）。
重なる窓を含み、重複関数の件数とは異なる。

C++ では humidity_solver.cpp の assignIdealRoomLoadLatent に未使用引数 xN、dt の警告を確認。
Python の単純な名前参照検索では初期化ファイルを除き68件の未使用 import 候補があるが、solar.py の再公開や get_artifact_file.py の文字列型注釈も含む。
調査値を合否に使わず、既存の警告と Ruff を優先。複雑度は変更関数ごとに比較し、誤検出とCI時間を評価してから自動判定を導入する。

### ⑨⑫　出力診断と複雑度の回帰試験（2026-12-19）

時系列出力の機器負荷または室参照の例外では、従来と同じ数値を返し、
`aircon_output_fallback` に step_index、unit、fields を残す。
fields は同じ取得処理で初期値に戻る列の組。停止中の正常なゼロや未知キーの旧APIにはこの警告を出さない。
機器自体の欠落と電力評価の失敗は従来どおり例外を伝播する。

[複雑度の回帰試験](../../engine/tests_py/test_solver_complexity.py) を既存の Engine / builder tests に含める。
engine で `python -m pytest tests_py/test_solver_complexity.py` を実行する。
製品 C++ 定義を字句走査し、新規関数の分岐指標を30以下に制限する。既存の超過分は関数別の現状値まで。選定関数の個別上限・深さと Python 起動処理の検査も継続する。

- C++ はコメントとリテラルを除き、if・case・for・while・catch・論理積・論理和・三項演算子を数えて1を加える。深さにはラムダや初期化子を含む。マクロ展開や参照型の && による差は人が確認する。
- Python は AST で条件・ループ・例外節・内包表記と論理演算を数えて1を加える。未使用 import は引き続き Ruff で扱う。
- 定義が見つからない、同名の候補が複数ある、または上限を超える場合に検査を失敗させる。移動・改名時は対象を追随させる。上限を引き上げる場合はPRに根拠を残す。
- 重複窓や名前の単純検索は、共通の初期化や再公開も拾うので集計にとどめる。全体の複雑度や新規関数を網羅する検査ではない。
