# VTSIMNX 環境変数一覧

`engine/app/settings.py` の `ENV_CATALOG` から生成。

C++ソルバの計算・診断用環境変数は [ソルバ環境変数一覧](solver_env_vars.md) を参照。

| 変数 | 既定 | 種別 | 説明 |
|---|---|---|---|
| `VTSIMNX_MAX_WORKERS` | 1 | int | ジョブ ThreadPool 上限 |
| `VTSIMNX_JOB_TTL_SEC` | 86400 | int | 完了ジョブ保持 TTL（0 で無効） |
| `VTSIMNX_MAX_JOB_RECORDS` | 1000 | int | ジョブレコード上限（0 で無効） |
| `VTSIMNX_ARTIFACT_TTL_SEC` | 604800 | int | 成果物 TTL（0 で無効） |
| `VTSIMNX_ARTIFACT_MAX_BYTES_PER_RUN` | 2147483648 | int | run あたり成果物上限バイト（0 で無効） |
| `VTSIMNX_ARTIFACT_MAX_TOTAL_BYTES` | 53687091200 | int | work 全体成果物上限バイト（0 で無効） |
| `VTSIMNX_ARTIFACT_CLEANUP_MIN_INTERVAL_SEC` | 300 | int | 稼働中 artifact cleanup の最短間隔 |
| `VTSIMNX_ARTIFACT_STORE` | local | str | 成果物ストア（local） |
| `VTSIMNX_REPLAY_TTL_SEC` | 604800 | int | 失敗 replay TTL（0 で無効） |
| `VTSIMNX_INPUT_CACHE_TTL_SEC` | 604800 | int | 入力キャッシュ TTL（0 で無効） |
| `VTSIMNX_KEEP_RUN_FILES` | (unset) | flag | run 入出力を残す |
| `VTSIMNX_PRETTY_INPUT` | (unset) | flag | 入力 JSON を pretty 書き出し |
| `VTSIMNX_INPUT_CACHE` | (unset) | flag | 入力 JSON キャッシュを使う |
| `VTSIMNX_INPUT_SERIES` | binary | str | ソルバへの入力時系列の渡し方（binary: float64 別ファイル / json: 全て JSON、Issue #203） |
| `VTSIMNX_SOLVER_TIMEOUT` | (unset) | int? | ソルバ subprocess タイムアウト秒（未設定/0 で無制限） |
| `VTSIMNX_API_KEY` |  | str | 単一 API キー（後方互換） |
| `VTSIMNX_API_KEYS` |  | str | 複数 API キー（カンマ/改行） |
| `VTSIMNX_API_KEYS_JSON` |  | str | API キー JSON 配列 |
| `VTSIMNX_RATE_LIMIT_PER_MIN` | 120 | int | API 分間レート上限（0 で無効） |
| `VTSIMNX_MAX_JSON_BODY_BYTES` | 268435456 | int | JSON ボディ上限（展開後含む、0 以下で無効） |
| `VTSIMNX_MAX_GZIP_BODY_BYTES` | 67108864 | int | gzip 転送サイズ上限（0 以下で無効） |
| `VTSIMNX_BUILDER_LOG_FILE` | (unset) | str? | builder ログの固定ファイル |
| `VTSIMNX_BUILDER_LOG_DIR` | (unset) | str? | builder ログ出力ディレクトリ |
