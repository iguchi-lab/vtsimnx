# FastAPI 起動と運用

## リリース版に切り替えるとき

1. 現在の `GET /version`、Git の commit、実行ファイルのハッシュ、起動方法、作業ディレクトリを記録します。設定ファイルや秘密情報をログやリポジトリにコピーしないでください。
2. 別ディレクトリで対象タグの API とソルバを準備し、同じタグの Python クライアントで最小例を確認します。旧版を切り戻せるよう残します。
3. 新規投入を一時停止し、全利用者の待機中と実行中の件数がともに 0 になってから切り替えます。再起動で中断したジョブは自動再投入されません。
4. 認証設定、作業領域、ワーカー数を保持して再起動します。`/health/live`、`/health/ready`、`/version` を確認し、実際に使うソルバのハッシュも照合してください。API の版番号だけでは古いバイナリの残存を検出できません。
5. 認証を要する処理が匿名では拒否されることを確認し、認証付きで最小例、全館、個別を試算してから受付を再開します。不一致時は旧版の API とソルバを組で戻し、同じ確認を行います。


このページは「どう起動するか」「運用時に何を見るか」の実務メモです。  
API 仕様（エンドポイント、入力、レスポンス、エラー）は `docs/api_reference.md` を参照してください。  
OS / apt / コンテナの依存固定は [`docs/server_dependencies.md`](docs/server_dependencies.md) を参照してください。

作業ディレクトリは **`engine/`** です（`app.main:app` を解決するため）。

公開運用では、起動前に API キーを環境変数へ読み込みます。未設定だと認証なしになります。正本は `/etc/vtsimnx/engine.env`（`VTSIMNX_API_KEY` / `VTSIMNX_API_KEYS` / `VTSIMNX_API_KEYS_JSON`）。詳細は `docs/api_reference.md`。

```bash
cd /path/to/vtsimnx/engine
set -a
. /etc/vtsimnx/engine.env
set +a
```

`engine.env` が root 専用（`chmod 600`）のときは `sudo` で読み込み、同じシェルから uvicorn を起動します。root で起動する場合、`fastapi` が `/home/ubuntu/.local` にある環境では次も必要です。

```bash
export HOME=/home/ubuntu
export PYTHONPATH="/home/ubuntu/.local/lib/python3.10/site-packages${PYTHONPATH:+:$PYTHONPATH}"
```

## 1. 最短起動

```bash
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

**推奨**: uvicorn `workers=1`（ジョブ表はプロセス内メモリのため）。並列実行数は環境変数で制御します。

```bash
export VTSIMNX_MAX_WORKERS=2   # ThreadPool 上限（既定 1）
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

確認:

```bash
curl -sS http://127.0.0.1:8000/health/live
curl -sS http://127.0.0.1:8000/health/ready
curl -sS http://127.0.0.1:8000/version
curl -sS http://127.0.0.1:8000/ping
# {"status":"ok"}
```

`/ping` は認証不要です。キーが有効かは、キーなしの保護エンドポイントが **401** になることで確認します。

```bash
curl -sS -o /dev/null -w "%{http_code}\n" http://127.0.0.1:8000/runs
# 401
```

公開運用では **TLS 終端（リバースプロキシ等）を前提**とし、`X-API-Key` を平文 HTTP で送らないでください。  
成果物の TTL / 容量は `VTSIMNX_ARTIFACT_TTL_SEC` 等で制御します（詳細は `docs/api_reference.md`）。

動作中の別runを保護するため、通常のTTL掃除はreplay・キャッシュ等の期限切れデータを対象とし、空のrunディレクトリを一括削除しません。当該runの終了時に自身の空ディレクトリを削除します。異常終了や期限切れ成果物の削除後に残った空ディレクトリは、全worker停止中に必要に応じて整理してください。  
この変更は空ディレクトリ削除の競合防止に限ります。複数worker間のジョブ状態・成果物TTL/容量管理の排他を保証するものではないため、引き続き `workers=1` を推奨します。  
ジョブレコードは `VTSIMNX_JOB_TTL_SEC`（既定 24h）と `VTSIMNX_MAX_JOB_RECORDS`（既定 1000）でメモリから prune されます。  
ジョブ TTL（24h）と成果物 TTL（7日）は別です。ジョブ記録が消えると `wait_for_run` では成果物が残っていても再開できません。

開発時のみ:

```bash
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## 2. 常駐起動（ログ付き）

`engine/` で実行します。公開運用では先に `engine.env` を読み込みます（上記）。pid は `engine/.uvicorn.pid`、ログは `engine/.uvicorn.log` です。

```bash
cd /path/to/vtsimnx/engine
set -a
. /etc/vtsimnx/engine.env
set +a
nohup python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000 >> .uvicorn.log 2>&1 &
echo $! > .uvicorn.pid
```

再起動（実行中ジョブは止まります）:

```bash
cd /path/to/vtsimnx/engine
kill "$(cat .uvicorn.pid)"
# 上と同じく env を読んでから nohup 起動
```

ログ確認:

```bash
tail -f .uvicorn.log
```

停止:

```bash
kill "$(cat .uvicorn.pid)"
```

venv 例:

```bash
./venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 >> .uvicorn.log 2>&1 &
echo $! > .uvicorn.pid
```

## 3. API 利用の最小フロー

推奨（非同期）:

1) `POST /runs` で `run_id` を得る  
2) `GET /runs/{run_id}` をポーリングし `succeeded` を待つ  
3) `GET /runs/{run_id}/result` で結果（`artifact_dir` 含む）を得る  
4) `/artifacts/{artifact_dir}/...` で成果物を取得する

互換（同期）:

1) `POST /run` を呼び出して `artifact_dir` を得る  
2) `/artifacts/{artifact_dir}/files` でキー一覧を得る  
3) `/artifacts/{artifact_dir}/download/{key}` で必要ファイルを取得する

例（非同期）:

```bash
RUN=$(curl -sS -X POST http://127.0.0.1:8000/runs \
  -H 'Content-Type: application/json' \
  -d '{"config": {"simulation": {"index": {"start":"2025-01-01T00:00:00Z","end":"2025-01-01T01:00:00Z","timestep":60,"length":60}}, "nodes": [{"key":"N1"}], "ventilation_branches": [], "thermal_branches": []}}')
echo "$RUN"
# {"run_id":"...","status":"queued","input_hash":"..."}
```

例（同期・互換）:

```bash
curl -sS -X POST http://127.0.0.1:8000/run \
  -H 'Content-Type: application/json' \
  -d '{"config": {"simulation": {"index": {"start":"2025-01-01T00:00:00Z","end":"2025-01-01T01:00:00Z","timestep":60,"length":60}}, "nodes": [{"key":"N1"}], "ventilation_branches": [], "thermal_branches": []}}'
```

```bash
curl -sS http://127.0.0.1:8000/artifacts/<artifact_dir>/files
curl -L -o schema.json http://127.0.0.1:8000/artifacts/<artifact_dir>/download/schema
curl -L -o solver.log http://127.0.0.1:8000/artifacts/<artifact_dir>/download/log
```

## 4. ログと artifact

- solver ログ本体は artifact 配下の `solver.log`
- builder ログは一時出力後、artifact 配下の `builder.log` に取り込み
- `manifest.json` には `result_files` と互換用 `files` マップを保存

## 5. よくある運用トラブル

| 症状 | 原因候補 | 対策 |
|---|---|---|
| しばらくして落ちる | `--reload` 利用 | 常駐運用は `--reload` なし |
| `/run` や `/runs` が返らない | solver ハング | `VTSIMNX_SOLVER_TIMEOUT` を設定 |
| ジョブ状態が別プロセスで見えない | uvicorn マルチワーカー | `workers=1` を使う |
| 同時実行を増やしたい | 既定ワーカー数 1 | `VTSIMNX_MAX_WORKERS` を設定 |
| プロセスが突然消える | OOM killer | 計算サイズ見直し、メモリ増強、システムログ確認 |
| 単発エラーで止まる | 単一ワーカー | systemd / supervisord で自動再起動 |

タイムアウト例:

```bash
export VTSIMNX_SOLVER_TIMEOUT=3600
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 6. 落ちたときの確認順

1. `.uvicorn.log`（または標準出力のリダイレクト先）  
2. `dmesg -T` / `/var/log/syslog` の OOM 記録  
3. 直前 run の artifact 内 `solver.log` / `builder.log`  
4. systemd 管理時は `journalctl -u <service-name> -n 200 --no-pager`

## 7. CLI 単発実行（/run と同経路）

HTTP サーバーを起動しない単発計算には、リポジトリルートで `python -m pip install ".[local]"` を使用し、従来どおりソルバーを `engine/build/vtsimnx_solver` に用意する。`local` はPydanticを明示し、FastAPI/uvicorn/httpxを必要としない。クライアントの互換性のためnumpy/pandas/requestsは基礎依存のまま維持する。任意の作業ディレクトリでは `PYTHONPATH` にソースの `engine` の絶対パスを指定する。

```bash
# リポジトリルートから例を検査・展開・実行
PYTHONPATH="$PWD/engine" python -m app.cli examples/ai_input/minimal_room.json --validate-only --unknown-keys error
PYTHONPATH="$PWD/engine" python -m app.cli examples/ai_input/minimal_room.json --build-only --output built-response.json
PYTHONPATH="$PWD/engine" python -m app.cli examples/ai_input/minimal_room.json --quiet --output result.json
```

`--build-only` は `/build` と同じ検査付きレスポンス（`config` が展開済みJSON）を返す。C++直接実行には `config` の中身をJSON保存して `vtsimnx_solver input.json output.json` と指定する。CLI単発計算結果は `/run` と同じ `result`・`warnings`・artifact 契約を維持する。終了コードは成功0、計算エラー1、入力/検査エラー2。従来の `python -m app.main input.json --quiet` もサーバー構成では利用できる。

## 8. 参考

- API仕様: `docs/api_reference.md`
- builder入力仕様: `docs/builder_json.md`
- 全体計算フロー: `docs/simulation_overview.md`




### ジョブ状態の保存と再取得

`work/jobs/<run_id>.json` に入力本体を含めない状態スナップショットを保存します。worker=1の前提です。正常に保存された完了結果・所有者IDはAPI再起動後も復元されます。実行中・待機中だったジョブは `failed` / `server_restarted` として復元し、自動再投入しません。既存のTTL・件数上限は保存状態にも適用します。更新前に終了していた旧版ジョブは、状態ファイルがないため復元対象外です。

クライアントはGETの接続切断・タイムアウトとHTTP 408/429/500/502/503/504を最大3回再試行します。POSTは再試行しません。待機を中断した場合は、例外の `detail["run_id"]` または保存していたIDで取得を再開できます。

```python
import vtsimnx as vt
response = vt.wait_for_run(base_url, run_id, timeout=3600, api_key=api_key)
output = response["result"]  # /runs/{id}/result と同じレスポンス形式
```

クライアントの遅延ロード結果として受け取る場合は `as_result=True` を指定します。
元の入力を送信せず、保存された結果の日時・認証を用いて系列を取得します。

```python
result = vt.wait_for_run(base_url, run_id, timeout=3600, api_key=api_key, as_result=True)
temperature = result.get_series_df("thermal_temperature")
```
