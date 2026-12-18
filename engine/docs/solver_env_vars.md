# ソルバの環境変数と計算条件の記録

数値計算の切替はソルバ起動前に設定する。通常の研究計算では変更せず、公開済みの版・入力・実行ファイルを固定することを推奨する。β機能のうち第1段階の乾き熱換気連成のみ既定で直接Newtonを試行する。ほかのβ機能は既定OFF。複数を同時に有効にしても全条件に対応するわけではない。

## 計算結果・解法に関わる変数

| 変数 | 未設定時 | 値・適用範囲 |
|---|---|---|
| `VTSIMNX_HEAT_SPEED` | ON | 1: 熱・風量の連成試行、0: 無効 |
| `VTSIMNX_STARTUP_FLOOR` | ON | 1: 起動時の風量候補補正、0: 無効 |
| `VTSIMNX_HEATING_CAPACITY_RESPONSE` | ON | 0: 個別暖房の能力超過時の熱応答推定を無効、1: 適用条件は従来どおり |
| `VTSIMNX_RH95_AFTER_FAN` | ON | 1: 増風後のRH95湿度候補更新、0: 無効 |
| `VTSIMNX_RH95_FIRST` | ON | 1: 湿りコイルのRH95候補を先行評価、0: 無効 |
| `VTSIMNX_THERMAL_WOODBURY` | OFF | 1: 熱行列の低ランク更新を試行（実験用。既定を維持すること） |
| `VTSIMNX_PRESSURE_PREDICTOR` | OFF | qr: 圧力NewtonのQR予測を試行 |
| `VTSIMNX_THERMAL_DIRECT_LU` | KLU利用可能ならKLU、それ以外はEigen | klu / eigen（lu、sparseluも可）: 直接熱ソルバの分解器選択 |

## β機能（熱換気連成の第1段階を除き未設定時OFF）

| 変数 | 値・適用範囲 |
|---|---|
| `VTSIMNX_BETA_COUPLING` | 0 / newton / anderson / picard / newton_direct / newton_hvac / auto_hvac / sequential_hvac。未設定なら小規模非空調で直接Newton、対象空調で解法のみ自動選択。0は従来法。詳しくは [auto_hvac](auto_hvac.md) |
| `VTSIMNX_BETA_HVAC_CONSTRAINTS` | 未指定は温度優先・直接還気RAC/電中研とダクトの全熱制約。0は第4段階を解除、1は湿度制御等も試用 |
| `VTSIMNX_BETA_DUCT_NEWTON` | [未指定時の標準条件と試験時の併用設定](hvac_constraints.md#duct-newton)。0でダクトの標準変更を解除 |
| `VTSIMNX_BETA_DUCT_COOLING_LIMIT` | 1: ダクト冷房の能力制約 |
| `VTSIMNX_BETA_DUCT_HEATING_LIMIT` | 1: ダクト暖房の能力制約 |
| `VTSIMNX_BETA_DUCT_MIN_SPEED` | 1: ダクト機の最低速度探索 |
| `VTSIMNX_BETA_DUCT_CYCLING` | 1: 低負荷電力モデル（物理モデルの変更） |
| `VTSIMNX_BETA_COIL_MOISTURE` | 1: 湿りコイルと水分回路網の連成 |
| `VTSIMNX_BETA_ROOM_CONDENSATION` | 顕熱と相変化熱を分ける温湿度計算で室内凝縮・表面結露を標準有効。0で解除、1で従来の明示試験 |
| `VTSIMNX_BETA_DUCT_EARLY_STOP` | 1: 最低速度探索におけるON試行の早期棄却 |

各機能の対象・併用条件・収支・注意事項は [hvac_constraints](hvac_constraints.md) を参照。`VTSIMNX_BETA_COUPLING` 未設定時の非空調回路では、圧力と温度を計算し、湿気・濃度・湿りエンタルピー・湿り空気密度・温度緩和を使用せず、空調機・全熱交換器がない、未知圧力・温度の合計64以下かつ各1以上の回路でのみ直接Newtonを最初に試行する。不採用時は従来法。未設定時のほかのβ機能と対象外の解法は変更しない。第2段階では、上記の湿気なし条件を、室の絶対湿度を解く水分連成ありの回路にも拡張する。湿度緩和1、潜熱連成なし、追加の吸放湿容量・水分コンダクタンスなし、当該時刻の発湿なし、室内・表面凝縮モデル無効の場合に限る。圧力・温度の合計64以下の制限は同じ。水分計算と収束判定を継続する既存の `newton_hvac` 経路を非空調回路で使う。湿気計算の有無や空調機の物理式は変更しない。64は密行列を使う初期標準化範囲であって物理的上限ではない。上の値を指定しただけで全ケースに適用されるわけではない。

## 診断用（未設定時OFF）

| 変数 | 値 |
|---|---|
| `VTSIMNX_AIRCON_PROFILE` | 1: 空調反復の内訳 |
| `VTSIMNX_COUPLING_PROFILE` | 1: 連成反復の内訳 |
| `VTSIMNX_COUPLING_TRACE` | 1: 連成反復の詳細記録 |
| `VTSIMNX_NEWTON_PROFILE` | 1: Newton試行の内訳 |
| `VTSIMNX_TIMINGS` | 設定されている場合、計測情報を記録（入力ログ設定からも有効化可能） |

## 出力への記録

ソルバ出力JSONの `solver_provenance` は成功時・エラー時に追加される。APIの成果物 `manifest.json` にも出力の一部として保存される。

- `version`: ソースのパッケージ版。
- `git_revision`: ビルド時のコミット。Git情報がなければ null。
- `git_tracked_dirty`: ビルド時に追跡済みファイルに差分があったか。未追跡ファイルは対象外。Git情報がなければ null。
- `klu_available`: ビルド時のKLU対応有無。
- `coupling_default_policy`: 環境変数未設定時の連成試行方針（`newton_direct_dry_small`）。実際の試行・採用はログで確認する。
- `fan_ratio_tolerance`: 最終ファン曲線の速度比に対する基本許容幅（実風量の一致判定や温度・湿度等の許容値は別）。
- `fan_trial_ratio_tolerance`: 増風予測・速度候補切替の判定幅。最終収束許容幅とは別。
- `environment`: 上記の許可リストだけを記録。未設定は null、空文字は空文字のまま記録。入力条件によって機能が適用されたかどうかはログ・診断を参照。

APIキーなどは列挙・記録しない。コミット情報のない配布物や dirty ビルドではコミットだけで実行ファイルの同一性を保証できないため、研究では入力とバイナリのSHA-256も保存する。
