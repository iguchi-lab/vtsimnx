# ソルバの環境変数と計算条件の記録

数値計算の切替はソルバ起動前に設定する。通常の研究計算では変更せず、公開済みの版・入力・実行ファイルを固定することを推奨する。変数名に BETA を含む機能にも、対象条件で標準有効なものがある。未設定と明示指定は区別して記録する。複数を同時に有効にしても全条件に対応するわけではない。

## 計算結果・解法に関わる変数

| 変数 | 未設定時 | 値・適用範囲 |
|---|---|---|
| `VTSIMNX_CRIEPI_LIFT_GUARD` | ON | 0 のみ電中研モデルの独自の温度差下限5 Kを無効化（比較検証用）。非正の温度差や未収束で停止する場合がある。 |
| `VTSIMNX_THERMAL_DIRECT_LU` | KLU利用可能ならKLU、それ以外はEigen | klu / eigen（lu、sparseluも可）: 直接熱ソルバの分解器選択 |

## 標準機能の解除と試験機能の指定

ダクトの標準制御は 接頭辞 VTSIMNX_BETA_ に続く `COUPLING`、`HVAC_CONSTRAINTS`、`DUCT_NEWTON`、`DUCT_COOLING_LIMIT`、`DUCT_HEATING_LIMIT` がすべて未設定の場合に適用する。どれかを明示すると実験用の組合せに移る。標準のダクト制御だけを解除する指定は `VTSIMNX_BETA_DUCT_NEWTON=0`。低負荷電力・湿りコイル連成の試験・早期棄却は未設定時OFF。最低速度探索の既定値は湿り空気方式と顕熱方式で異なる。

| 変数 | 値・適用範囲 |
|---|---|
| `VTSIMNX_BETA_COUPLING` | 0 / newton / newton_direct / newton_hvac / auto_hvac / sequential_hvac。旧 anderson / picard は newton（初期値予測）の互換名。未設定なら小規模非空調で直接Newton、対象空調で解法のみ自動選択。0は従来法。詳しくは [auto_hvac](auto_hvac.md) |
| `VTSIMNX_BETA_MOIST_PT` | 自動 | 湿り空気方式を明示した場合、未設定で縮約PTXを試す。0 は逐次法、newton_moist_coupled と旧名 newton_moist_repeat は縮約PTX。詳細は [解法選択](auto_hvac.md) を参照。 |
| `VTSIMNX_BETA_HVAC_CONSTRAINTS` | 未指定または厳密に `1` のとき直接還気の能力制約を有効化。湿度制御の連成は `1` のみ。湿度優先の冷房回路の候補判定では、空文字や `0` を含め指定の有無を確認する。ダクトの標準制御条件は上記参照 |
| `VTSIMNX_BETA_DUCT_NEWTON` | [未指定時の標準条件と試験時の併用設定](hvac_constraints.md#duct-newton)。0でダクトの標準変更を解除 |
| `VTSIMNX_BETA_DUCT_COOLING_LIMIT` | 標準時ON。試験時の1には DUCT_NEWTON の有効化と COUPLING=auto_hvac または newton_hvac が必要（冷房） |
| `VTSIMNX_BETA_DUCT_HEATING_LIMIT` | 標準時ON。冷房と同じ併用条件で暖房の制約を指定 |
| `VTSIMNX_BETA_DUCT_MIN_SPEED` | ダクト冷房能力制限が有効な場合に限る。湿り空気方式の単一ダクト冷房では最低速度での再試行と送風候補を既定で使用。0 で両方無効。顕熱方式の最低速度探索は従来どおり 1 で有効 |
| `VTSIMNX_BETA_DUCT_HEATING_RESTART` | 1: 湿り空気方式で単一ダクト暖房の停止試算後に最低速度で再試行。既定OFF。ダクトの暖冷房能力制限が有効で、DUCT_MIN_SPEED が無効化されていない場合のみ |
| `VTSIMNX_BETA_DUCT_CYCLING` | 1: 低負荷電力モデル（物理モデルの変更） |
| `VTSIMNX_DUCT_COOLING_EXTRAPOLATION_MAX_C` | 研究用。ダクト冷房の吸込温度が35℃を超えたときに外挿を許す上限 [℃]。既定は外挿なし。機器の保証範囲を変更する設定ではない。 |
| `VTSIMNX_BETA_COIL_MOISTURE` | 1: 湿りコイルと水分回路網の連成 |
| `VTSIMNX_BETA_ROOM_CONDENSATION` | 温湿度計算で室内凝縮・表面結露を標準有効（湿り空気方式を含む）。0で解除。1は解法の自動選択を抑止。未指定は解法の自動選択を許可。空文字を含む1以外の明示値は解除 |
| `VTSIMNX_BETA_DUCT_EARLY_STOP` | 1: 最低速度探索におけるON試行の早期棄却 |

各機能の対象・併用条件・収支・注意事項は [hvac_constraints](hvac_constraints.md) を参照。`VTSIMNX_BETA_COUPLING` 未設定時の非空調回路では、圧力と温度を計算し、湿気・濃度・湿りエンタルピー・湿り空気密度・温度緩和を使用せず、空調機・全熱交換器がない、未知圧力・温度の合計64以下かつ各1以上の回路でのみ直接Newtonを最初に試行する。不採用時は従来法。第2段階では、上記の湿気なし条件を、室の絶対湿度を解く水分連成ありの回路にも拡張する。湿度緩和1、潜熱連成なし、追加の吸放湿容量・水分コンダクタンスなし、当該時刻の発湿なし、室内・表面凝縮モデル無効の場合に限る。圧力・温度の合計64以下の制限は同じ。水分計算と収束判定を継続する既存の `newton_hvac` 経路を非空調回路で使う。湿気計算の有無や空調機の物理式は変更しない。64は密行列を使う初期標準化範囲であって物理的上限ではない。上の値を指定しただけで全ケースに適用されるわけではない。

## 診断用（未設定時OFF）

| 変数 | 値 |
|---|---|
| `VTSIMNX_AIRCON_PROFILE` | 1: 空調反復の内訳、2: 外側反復と破棄した時刻試行の時間も記録 |
| `VTSIMNX_COUPLING_PROFILE` | 1: 連成反復の内訳 |
| `VTSIMNX_COUPLING_TRACE` | 1: 連成反復の詳細記録 |
| `VTSIMNX_NEWTON_PROFILE` | 1: Newton試行の内訳 |
| `VTSIMNX_TIMINGS` | 設定されている場合、計測情報を記録（入力ログ設定からも有効化可能） |

上の表は、出力に記録する環境変数の一覧である。これとは別に、`VTSIMNX_DATA_PROFILE=1` を指定すると、入力更新・状態の保存と復元・求解・収集・書込みなどの処理別の時間を `timings` に加える（[計測の記録](../../docs/records/data_profile_420.md)）。計測だけの設定で結果に影響せず、環境変数の記録には含まれない。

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
