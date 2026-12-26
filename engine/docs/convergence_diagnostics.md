# 収束診断と失敗入力の再実行

計算が止まったときの調べ方と、保存された入力を再実行する手順です。過去の収束不良の原因と修正は[記録](../../docs/records/convergence_fixes_2026-11-13.md)にあります。

## 調べる順番

1. エラーの `code` とメッセージで、どの計算が止まったかを見る。

| `code` | 止まったところ | 次に見るもの |
|---|---|---|
| `pressure_not_converged` | 換気の圧力 | `error.pressure_diagnostics` の `worst_residual`（節点名と残差）。[試行地図](pressure_solve_pipeline.md) |
| `thermal_not_converged`、`humidity_not_converged` | 熱・湿気。物理範囲を外れた候補を含む | メッセージの節点名と値 |
| `coupling_max_iterations` | 圧力・熱・湿気の連成、または最終受理検査 | `VTSIMNX_COUPLING_PROFILE=1`、`VTSIMNX_COUPLING_TRACE=1` で、収束を妨げた量と節点を調べる |
| `aircon_max_iterations` | 空調の発停・能力・風量 | `VTSIMNX_AIRCON_PROFILE=1`。[読み方](aircon_constraint_profile.md#計測の読み方) |

2. 同時求解が不採用でも、逐次法で解ければエラーにはならない。不採用の理由は[解法の自動選択](auto_hvac.md#出力)の表で調べる。
3. `VTSIMNX_BETA_COUPLING=0` で逐次法だけにして、結果と成否を比べる。空調の能力制御も変わり得るので、[比較の条件](auto_hvac.md#7-環境変数と比較)を確認する。
4. 許容値を変えて通すのは最後にする。許容値を緩めると、収支の誤差も一緒に大きくなる。

非物理的な温度・絶対湿度の候補は、節点名と値を付けてエラーになる。元の値へ戻して成功とは扱わない。反復の収束の考え方は[反復法の数学](../../docs/math/06_fixed_point.md)にある。

## 失敗時の保存

solver がエラーを返す、クラッシュする、出力 JSON が読めない場合、`engine/work/runs/<run_id>/replay/` に以下を保存する。

- `input.json.gz`: solver に渡したバイト列そのまま（builder 展開後）。
- `replay.json`: 入力と solver 実行ファイルの SHA-256、run ID、失敗理由、時刻。

通常成功時には作らない。API の後処理でも残り、公開ダウンロードのファイル一覧には追加しない。保存失敗はログに記録し、元の solver エラーを隠さない。`VTSIMNX_KEEP_RUN_FILES=1` の場合は通常の input/output も API 後処理で保持する。

replay は調査用のローカル保存で、公開 artifacts の容量上限とは別管理。API 起動時・完了時の掃除で次を削除する。

| 環境変数 | 既定 | 対象 |
|---|---|---|
| `VTSIMNX_REPLAY_TTL_SEC` | 604800（7日） | `work/runs/<id>/replay/`（0 で無効） |
| `VTSIMNX_INPUT_CACHE_TTL_SEC` | 604800（7日） | `work/cache_inputs/*.json`（0 で無効） |

あわせて中身が空になった `work/runs/<id>/` も削除する。入力だけでは実行ファイルを復元できないため、検証するバイナリも別途保存する。

## 再実行

元の計算ディレクトリを使わず、新しい出力ディレクトリを指定する。

```bash
cd engine
python3 tools/replay_failure.py work/runs/<run_id>/replay \
  --solver /path/to/original/vtsimnx_solver --out /path/to/new/replay-output
```

同じ solver バイナリかハッシュで確認する。修正版との比較時だけ `--allow-different-solver` を付ける。入力のハッシュ不一致は常に停止する。既存出力ディレクトリへの上書きは拒否する。再現した計算自体がエラーならコマンドも非ゼロで終了する。

これは入力全体の再実行であり、途中状態からの再開ではない。年間計算を途中から再現するには、壁体・材料・空調状態を含むチェックポイントが別途必要。現時点では年月日の入力切り出しで代用しない。

## 湿度境界のログ

`latent_boundary` には更新元 `stage=capacity/airflow`、実際の潜熱モデル分岐 `regime`、吸込・吹出温度、吸込湿度、変更前後の吹出湿度、目標RH、風量、顕熱・潜熱、凝縮量、再計算要求を記録する。verbosity 1 では湿度変更時、2 では各評価時に出す。

潜熱がゼロと非ゼロを往復する際は、同じ時刻で `regime` と `x_in/x_old/x_new` を比較する。例えば `coil_dry_or_inactive` と `coil_wet` の交互変化なら、湿度更新の上書きとは区別してコイルの分岐条件を調べる。診断のために潜熱をゼロへ固定したり、許容誤差を広げたりしない。

## 回帰検証

```bash
cd engine
PYTHONPATH=.. python3 -m pytest tests_py/test_convergence_safety.py tests_py/test_failure_replay.py
PYTHONPATH=.. python3 -m pytest tests_py/physics
```

`VTSIMNX_TEST_SOLVER=/path/to/baseline` を指定すれば同じ安全性テストを修正前バイナリにも適用できる。今回追加した異常温度、異常湿度、極小緩和の7ケースは修正前に成功を返してしまうことを確認した。
