# Refactoring Backlog

最終更新: 2026-11-15

進捗の正本は [GitHub Issue #35](https://github.com/iguchi-lab/vtsimnx/issues/35)。本書は設計時の受け入れ条件を残す。検証を伴う今回の変更は [改良記録](../../../docs/records/issue_improvements_2026-11-14.md) を参照。

2026-11-15追記: [圧力の疎行列化](../../../docs/records/pressure_sparse_blocks_2026-11-15.md) と
[反復中の風量式の列挙型化](../../../docs/records/flow_dispatch_2026-11-15.md) を実施。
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

