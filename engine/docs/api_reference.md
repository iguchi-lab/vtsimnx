# API Reference

このドキュメントは `app/main.py` の FastAPI エンドポイント仕様をまとめたものです。

入力の意味は [`../../docs/ai_input_guide.md`](../../docs/ai_input_guide.md)、文書の層は [`../../docs/README.md`](../../docs/README.md) です。この文書は HTTP の契約です。

```mermaid
flowchart LR
    CLI["client / SDK"] --> API["FastAPI"]
    API --> VAL["/validate /build"]
    API --> JOB["/runs 非同期"]
    API --> SYNC["/run 同期"]
    JOB --> SOL["C++ solver"]
    SYNC --> SOL
    SOL --> ART["artifacts"]
    ART --> DL["/artifacts/.../download"]
```

## Base URL

- 例: `https://api.example.com`（**公開運用は TLS 終端を前提**）
- ローカル開発例: `http://127.0.0.1:8000`

## 認証

- ヘッダ: `X-API-Key`
- 有効化: 次のいずれかが非空のとき
  - `VTSIMNX_API_KEY`（単一）
  - `VTSIMNX_API_KEYS`（カンマ/改行区切り。`id:secret` 形式可）
  - `VTSIMNX_API_KEYS_JSON`（`[{"id":"ops","key":"...","revoked":false}]`）
- 未設定時は認証なし（ローカル開発用）
- 照合は定数時間比較。失効キー（`revoked: true`）は拒否
- キー秘密はログに出ません（監査ログは `key_id` のみ）
- レート制限: `VTSIMNX_RATE_LIMIT_PER_MIN`（既定 120、0 で無効）
- 認証不要: `/ping`, `/health/live`, `/health/ready`, `/version`

## エンドポイント一覧

| Method | Path | 用途 |
|---|---|---|
| GET | `/health/live` | プロセス生存（liveness） |
| GET | `/health/ready` | solver / work / 依存の準備（readiness） |
| GET | `/version` | API / client / solver / schema バージョン |
| GET | `/ping` | 後方互換ヘルス（live と同等） |
| POST | `/runs` | 非同期ジョブ投入（推奨） |
| GET | `/runs/{run_id}` | ジョブ状態・進捗 |
| GET | `/runs/{run_id}/result` | 完了時の結果取得 |
| DELETE | `/runs/{run_id}` | ジョブキャンセル |
| POST | `/run` | 同期シミュレーション（互換・デバッグ用） |
| POST | `/validate` | 入力検査のみ（ソルバなし） |
| POST | `/build` | builder 展開のみ（ソルバなし） |
| GET | `/artifacts/{artifact_dir}/manifest` | 実行結果メタ情報取得 |
| GET | `/artifacts/{artifact_dir}/files` | ダウンロード可能キー一覧取得 |
| GET | `/artifacts/{artifact_dir}/download/{key}` | artifact ファイル実体ダウンロード |

ジョブ表はプロセス内メモリ上に保持します。**uvicorn は `workers=1` を推奨**します（マルチワーカーではジョブ状態を共有しません）。並列度は `VTSIMNX_MAX_WORKERS`（既定 1）で制御します。

### Artifact 保持ポリシー

環境変数の正本一覧は [`env_vars.md`](env_vars.md)（`python -m app.settings` で再生成可）。

| 環境変数 | 既定 | 意味 |
|---|---|---|
| `VTSIMNX_ARTIFACT_TTL_SEC` | 604800（7日） | 成果物 TTL（0 で無効） |
| `VTSIMNX_ARTIFACT_MAX_BYTES_PER_RUN` | 2GiB | run あたり上限（0 で無効）。超過時は巨大結果を削除しログ/manifest/error.json のみ残す |
| `VTSIMNX_ARTIFACT_MAX_TOTAL_BYTES` | 50GiB | work 全体上限（0 で無効） |
| `VTSIMNX_ARTIFACT_CLEANUP_MIN_INTERVAL_SEC` | 300 | 稼働中 cleanup の最短間隔（run 完了後に debounce 実行） |
| `VTSIMNX_ARTIFACT_STORE` | `local` | 保存先（現状 local のみ。抽象化済み） |
| `VTSIMNX_REPLAY_TTL_SEC` | 604800（7日） | 失敗再現用 `work/runs/*/replay/` の TTL（0 で無効） |
| `VTSIMNX_INPUT_CACHE_TTL_SEC` | 604800（7日） | `work/cache_inputs/` の TTL（0 で無効） |

起動/終了時に加え、**run 完了後**にも TTL・全体上限に基づき掃除します（最短間隔で debounce）。実行中 run の成果物は削除対象外です。認証有効時は成果物に `owner_key_id` が付き、他キーからの取得は 403 になります。

### ジョブレコード保持

| 環境変数 | 既定 | 意味 |
|---|---|---|
| `VTSIMNX_JOB_TTL_SEC` | 86400（24h） | 完了ジョブのメモリ保持 TTL（0 で無効） |
| `VTSIMNX_MAX_JOB_RECORDS` | 1000 | ジョブレコード上限（0 で無効）。超過時は完了済みを古い順に削除 |

**ジョブ TTL と成果物 TTL は意図的に別**です。ジョブ表（`/runs/{id}` の状態・`wait_for_run` が参照する記録）は既定 24 時間、成果物ディレクトリは既定 7 日です。ジョブ TTL 経過後は成果物ファイルが残っていても `wait_for_run` では結果を再取得できません（artifact API で `artifact_dir` が分かる場合のみ直接取得できます）。揃える場合は両方の環境変数を同じ秒数に設定してください。

solver が `status=error` / `error` を返した場合、ジョブ API 上は **`failed`** になります（`succeeded` にはしません）。

---

## GET /health/live

### Response 200

```json
{"status":"ok"}
```

## GET /health/ready

### Response 200 / 503

```json
{
  "status": "ok",
  "checks": {
    "solver_binary": {"ok": true, "path": ".../build/vtsimnx_solver"},
    "work_dir": {"ok": true, "path": ".../work"},
    "python:fastapi": {"ok": true}
  }
}
```

## GET /version

`max_workers` は、同時に計算する件数（`VTSIMNX_MAX_WORKERS`）です。

`input_features` は、このサーバーが読める入力の追加機能の一覧です。`series_refs` があれば、時系列の共有（[仕様 第三章 §6.1](../../docs/specification/03_raw_json.md#61-時系列の共有)）を使えます。

`api_version` / `client_version` は `pyproject.toml` の `project.version` を正本とします（`engine/app/versioning.py`）。

```json
{
  "api_version": "<pyproject project.version>",
  "client_version": "<installed or same as api_version>",
  "solver": {"path": "...", "present": true},
  "schema_format_version": 5
}
```

## GET /ping

### Response 200

```json
{"status":"ok"}
```

---

## POST /validate

入力 JSON を検査する（ソルバは起動しない）。要求ボディは `POST /run` と同じ `SimulationRequest`。

未知キー・必須項目・参照・意図のずれを、同じ形の `issues` で返す。`ok=false` でも HTTP は 200（リクエスト自体の型不正は 422）。

```json
{
  "ok": false,
  "issues": [
    {
      "code": "unknown_field",
      "message": "heat_source[0] に未定義のフィールド 'typo_watt' があります",
      "path": ["heat_source", 0, "typo_watt"],
      "severity": "error",
      "hint": "未定義キーを削除してください。"
    }
  ]
}
```

`unknown_keys=error` を付けると、`ac_spec` / `heat_source` / `humidity_source` 内部の未知キーも error になります。入力の意味と警告コードは [`../../docs/ai_input_guide.md`](../../docs/ai_input_guide.md) です。

## POST /build

builder で展開した計算用 JSON と生成件数を返す（ソルバは起動しない）。要求ボディは `POST /run` と同じ。

```json
{
  "ok": true,
  "issues": [],
  "stats": {
    "nodes": 12,
    "thermal_branches": 20,
    "ventilation_branches": 8
  },
  "config": {}
}
```

`ok=false` のとき `config` と `stats` は null です。

---

## POST /runs

非同期ジョブを投入し、即時に `run_id` を返します。同一入力（canonical JSON の sha256）が `queued` / `running` の既存ジョブと一致する場合は、その `run_id` を **200** で返します。

### Request Body

`POST /run` と同じ（`config` / `debug` / `add_*`）。

### Response 202（新規） / 200（重複）

```json
{
  "run_id": "a1b2c3...",
  "status": "queued",
  "input_hash": "sha256hex..."
}
```

## GET /runs/{run_id}

### Response 200

```json
{
  "run_id": "a1b2c3...",
  "status": "running",
  "input_hash": "...",
  "created_at": "...",
  "started_at": "...",
  "finished_at": null,
  "progress": {"stage": "solver", "message": "running solver"},
  "artifact_dir": null,
  "error": null
}
```

`status`: `queued` | `running` | `succeeded` | `failed` | `cancelled`

## GET /runs/{run_id}/result

成功した実行では `result.pressure_diagnostics` に圧力求解の診断を返します。
失敗した実行では、診断がある場合に `GET /runs/{run_id}` の
`error.pressure_diagnostics` と、このエンドポイントの HTTP 500 の
`error.pressure_diagnostics` から取得できます。詳細ログの有効化は不要です。

- `events` は時系列順の先頭128件、`event_count` は総数、
  `omitted_event_count` は一覧に入らなかった件数です。
  `last_event` は省略の有無にかかわらず最後のイベントを示し、記録がなければ `null` です。
- 各イベントの `timestep` は助走期間を含む1始まりのステップです。
  `kind` は `initial_rejection`、`mixed_opening_fallback`、`fixed_wind_retry`、
  `wind_continuation`、`final_rejection` のいずれかです。
  `accepted` はその圧力候補の採否、`method` は採用解法などの既存の圧力解法名です。
- `worst_residual` は評価できた未知圧ノードのうち流量収支残差の絶対値が最大の
  ノード名 `node` と、符号付き残差 `signed_m3_s` を含みます。
  正は流入超過です。残差が得られない場合は `null` です。
- 同一風圧での再試行には `seed` と `refine`、風圧継続には
  `divisions`、`segment`、`at_target` が加わります。
  `at_target: false` の採用候補は次段の初期値であり、時刻の最終解ではありません。
  圧力不収束時は `final_rejection` に `tolerance_m3_s` も入ります。

完了時のみ `POST /run` と同じ `SimulationResponse` を返します。未完了は **409**。

## DELETE /runs/{run_id}

`queued` は即キャンセル。`running` はキャンセルフラグを立て、可能なら solver 子プロセスを terminate します。

---

## POST /run

builder 入力 (`config`) を受け取り、solver 実行結果を**同期**で返します（互換 API。長時間計算は `POST /runs` を推奨）。

### Request Body

```json
{
  "config": {
    "simulation": {
      "index": {
        "start": "2025-01-01T00:00:00Z",
        "end": "2025-01-01T01:00:00Z",
        "timestep": 60,
        "length": 60
      }
    },
    "nodes": [{"key": "N1"}],
    "ventilation_branches": [],
    "thermal_branches": []
  },
  "unknown_keys": "strip",
  "debug": false,
  "debug_verbosity": 2,
  "add_surface": null,
  "add_aircon": null,
  "add_capacity": null,
  "add_moisture_capacity": null,
  "add_surface_solar": null,
  "add_surface_nocturnal": null,
  "add_surface_radiation": null,
  "add_surface_radiation_exclude_glass": null
}
```

- `config` (required): builder 入力 JSON（OpenAPI 上は `RawSimConfig`。詳細フィールドは `docs/builder_json.md`）
- `unknown_keys` (optional, default `"strip"`): 未知フィールドの扱い
  - `"strip"`: 削除して `warning_details` に `unknown_field_stripped` を載せる（互換）
  - `"error"`: **422** で拒否（実行しない）
- `debug` (optional, default `false`): ログ冗長度制御をデバッグ寄りにする
- `debug_verbosity` (optional, default `2`): `debug=true` 時の最小 verbosity
- `add_*` 系 (optional): builder の各展開処理を API から上書き制御
  - `null` / 省略は「未指定」（`raw_config.builder` → トップレベル → 既定値の順で解決）
  - `add_moisture_capacity=false` は湿気容量の無効化（フィールド除去）。材料側ノードへ展開しない別モデルにはしない。詳細は `docs/moisture_network_phase1.md` / `docs/builder_json.md`

### Response 200

```json
{
  "result": {
    "artifact_dir": "run_20260312_abcdef12",
    "result_files": {
      "schema": "schema.json"
    },
    "log_file": "solver.log"
  },
  "warnings": [],
  "warning_details": []
}
```

#### 計測値 `result.metrics`

ソルバが助走を含む全時刻を通して集計した値です。計算結果の合否や精度を表すものではなく、計算時間の内訳と解法の動作を調べるために使います。項目は互換保証の対象外です。

| 項目 | 内容 |
|---|---|
| `solve_timesteps` | 完了した時刻数（助走を含む） |
| `outer_iterations`、`_mean`、`_max` | 外側反復（空調制御・受理検査・凝縮補正による再求解）の合計、1時刻の平均、最大 |
| `outer_iterations_ge3`、`_share` | 外側反復が3回以上の時刻数と割合 |
| `coupled_iterations` | 内側連成反復の合計 |
| `pressure_solve_calls` | 圧力だけを単独で解いた回数。同時求解の内部の計算は含まない |
| `pressure_newton_accepted`、`pressure_newton_iterations` | 自作の解法で受理した回数、反復回数 |
| `pressure_fallback_count` | 集約などの代替解法を使った回数 |
| `pressure_wind_continuation_attempts`、`_accepted` | 風圧継続の試行と採用の回数 |
| `pressure_solver` | 圧力計算の実装（`native`）。旧 `pressure_ceres_*` と `pressure_newton_to_ceres` は出力終了 |
| `thermal_full_builds`、`thermal_rhs_only_builds` | 熱の行列を組み直した回数、右辺だけを更新した回数 |
| `humidity_pattern_analyzes`、`humidity_factorizes` | 湿気の行列の構造解析と数値分解の回数 |
| `humidity_rhs_only_solves`、`humidity_solution_reuse` | 分解を再利用した回数、解をそのまま再利用した回数 |
| `aircon_on_off_recalc`、`aircon_capacity_recalc`、`aircon_flow_adjust_recalc`、`aircon_supply_humidity_recalc` | 空調が再計算を求めた回数。順に発停、能力、風量、吹出湿度 |
| `aircon_recalc_total`、`aircon_capacity_recalc_share`、`aircon_recompute_reasons_mask` | 上の4項目の合計、能力の割合、発生した理由のビット和 |
| `off_outlet_retry_accepted`、`off_outlet_retry_rejected` | 逆モード吹出の OFF 再試行（[仕様 第十一章 §2.5](../../docs/specification/11_equipment.md#25-逆モード吹出の時間段階再試行)）の採用と失敗の回数 |
| `pressure_ms`、`thermal_ms`、`humidity_ms`、`aircon_ms` | 処理別の時間 [ms]。同時求解、状態の保存・復元、出力の時間を含まないので、合計は全体の計算時間より小さい |
| `hvac_final` | 空調のある温度計算で完了した時刻数と最終求解方式（顕熱・湿り空気共通） |
| `auto_hvac`、`auto_band` | 解法の自動選択と温度境界候補の集計（[解法の自動選択](auto_hvac.md#出力)） |
| `room_condensation`、`surface_condensation`、`surface_frost_unmodeled`、`room_condensation_corrections` | 凝縮・結露の発生記録と補正回数（[機器制約](hvac_constraints.md)） |
| `rac_rated_cop_estimates` | RAC の冷房電力式が0以下となり、圧縮機電力を定格COPで推定した記録（[仕様 第十二章 §3.2](../../docs/specification/12_power.md#32-低外気温で電力式が0以下となる場合)）。時刻（助走を含む1始まりの `step`）、機器、電力 W、電力量 kWh |

対象の計算がないとき、`hvac_final`、`auto_hvac`、`auto_band`、凝縮、`rac_rated_cop_estimates` の項目は省略します。所要時間の区間は `result.timings`、版と環境変数の記録は `result.solver_provenance`、過飽和の記録は `result.supersaturation` です。

### Error Response

すべてのエラーは次の形に統一されます。

```json
{
  "error": {
    "code": "invalid_config",
    "message": "...",
    "path": ["nodes", 0, "key"],
    "hint": "...",
    "run_id": "..."
  }
}
```

`path` / `hint` / `run_id` は省略されることがあります。

#### 代表的な `error.code`

| code | HTTP | 意味 |
|---|---|---|
| `unauthorized` | 401 | API キー不正・欠落 |
| `rate_limited` | 429 | レート制限超過 |
| `invalid_gzip` / `gzip_too_large` / `body_too_large` | 400/413 | gzip 不正、圧縮ボディ上限、JSONボディ上限（非圧縮を含む） |
| `validation_error` / `unknown_field` | 422 | Pydantic / 未知キー |
| `invalid_config` / `invalid_config_missing_field` | 400 | builder 入力不正 |
| `artifact_not_found` / `manifest_not_found` / `file_not_found` | 404 | 成果物欠落 |
| `forbidden_artifact` / `forbidden_run` | 403 | 所有者キー不一致 |
| `not_ready` / `cancelled` | 409 | 非同期ジョブ未完了/取消 |
| `internal_error` / `solver_binary_not_found` / `solver_timeout` / `solver_execution_failed` | 500 | 実行時エラー |

#### 422 Unprocessable Entity（未知フィールド・`unknown_keys=error`）

```json
{
  "error": {
    "code": "unknown_field",
    "message": "...",
    "path": ["config", "nodes[0]", "typo"],
    "hint": "...",
    "details": [ { "type": "unknown_field", "loc": ["config", "nodes[0]", "typo"], "msg": "..." } ]
  }
}
```

#### 400 Bad Request（入力不正）

```json
{
  "error": {
    "code": "invalid_config",
    "message": "..."
  }
}
```

#### 500 Internal Server Error（実行時エラー）

```json
{
  "error": {
    "code": "internal_error",
    "message": "...",
    "run_id": "..."
  }
}
```

---

## GET /artifacts/{artifact_dir}/manifest

artifact ディレクトリ配下の `manifest.json` を返します。

### Response 200（例）

```json
{
  "created_at": "2026-03-12T00:00:00+00:00",
  "output": {
    "artifact_dir": "run_20260312_abcdef12",
    "result_files": {
      "schema": "schema.json"
    },
    "log_file": "solver.log",
    "builder_log_file": "builder.log"
  },
  "result_files": {
    "schema": "schema.json"
  },
  "files": {
    "schema": "schema.json",
    "log": "solver.log",
    "builder_log": "builder.log",
    "manifest": "manifest.json"
  }
}
```

---

## GET /artifacts/{artifact_dir}/files

`download/{key}` に渡せるキー一覧を返します。

### Response 200（例）

```json
{
  "artifact_dir": "run_20260312_abcdef12",
  "keys": ["schema", "log", "builder_log", "manifest"]
}
```

---

## GET /artifacts/{artifact_dir}/download/{key}

キーで指定したファイルを返します。  
`key` は `/artifacts/{artifact_dir}/files` で取得したもののみ利用してください。

### 例

```bash
curl -L -o schema.json http://127.0.0.1:8000/artifacts/<artifact_dir>/download/schema
curl -L -o solver.log  http://127.0.0.1:8000/artifacts/<artifact_dir>/download/log
```

---

## 補足

- `Content-Encoding: gzip` のリクエストボディを受け付けます。
- `VTSIMNX_MAX_JSON_BODY_BYTES`（既定256 MiB）は非圧縮ボディとgzip展開後の両方に適用します。gzipの転送サイズは別途 `VTSIMNX_MAX_GZIP_BODY_BYTES`（既定64 MiB）で制限します。それぞれ0以下ならその上限を無効にします。
- 上限超過はJSON解析・ジョブ登録の前に413で拒否します。Content-Lengthがない場合や実サイズより小さい場合も、受信したチャンクの合計で検査します。宣言された長さが上限を超えれば、ボディを読む前に拒否します。
- `artifact_dir` および配布ファイルはパストラバーサル対策済みです。
- 成果物取得は `/artifacts/...` に一本化しています。`/work` の静的公開は行いません。
- OpenAPI は起動後に `/docs`（Swagger UI）と `/openapi.json` でも参照できます。
