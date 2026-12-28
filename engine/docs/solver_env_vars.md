# ソルバの環境変数と計算条件の記録

数値計算の切替はソルバ起動前に設定する。通常の研究計算では変更せず、公開済みの版・入力・実行ファイルを固定することを推奨する。変数名に BETA を含む機能にも、対象条件で標準有効なものがある。未設定と明示指定は区別して記録する。複数を同時に有効にしても全条件に対応するわけではない。

## 計算結果・解法に関わる変数

| 変数 | 未設定時 | 値・適用範囲 |
|---|---|---|
| `VTSIMNX_CRIEPI_LIFT_GUARD` | ON | 0 のみ電中研モデルの独自の温度差下限5 Kを無効化（比較検証用）。非正の温度差や未収束で停止する場合がある。 |

## 比較試験の設定を選ぶ

比較に使う BETA 変数は7個。ソルバ起動時に読み、同一実行の計算と履歴記録で同じ値を参照する。通常の計算では**すべて未設定**にする。接頭辞 VTSIMNX_BETA_ は開発時からの名称で、未設定時に使う縮約PTXや空調制御も含む。空文字列や `0` を一括設定すると、標準の自動選択から外れる場合がある。

| 目的 | 変数（接頭辞を省略） | 扱い |
|---|---|---|
| 解法・制約の比較 | COUPLING、HVAC_CONSTRAINTS、DUCT_NEWTON | 標準経路との比較に使用。対象機器と併用条件を下表で確認する |
| 水分・結露・最低速度の比較 | COIL_MOISTURE、ROOM_CONDENSATION、DUCT_MIN_SPEED | 計算方式によって既定の適用範囲が異なる。物理条件の変更を伴う場合がある |
| 既定で無効の試験機能 | DUCT_CYCLING | 目的に合わせて個別に指定する。標準AUTOの逆負荷時の停止再求解には指定不要 |

[比較ツール](../tools/compare_solvers.py) は、各入力を現行7変数・廃止済み5変数が未設定の状態で比較し、記録した指定があれば別の比較も行う。記録対象外の値や他の環境変数まで復元する機能はない。過去に保存した入力に指定の記録がない場合、元の実行環境は推定できない。

## 残す比較設定の根拠（2026-12-29）

| 設定 | 利用箇所と維持理由 |
|---|---|
| COUPLING | `coupled_solver_policy.cpp`：標準の自動選択と逐次参照、縮約 PTX の照合 |
| HVAC_CONSTRAINTS | `heating_constraint.h`、`aircon_humidity_control.h`：能力・湿度制御の比較 |
| DUCT_NEWTON | `hvac_options.h`：風量連成と暖冷房能力上限の独立検査 |
| DUCT_MIN_SPEED | `duct_operating_point.h`：最低速度・停止再試行の検証 |
| DUCT_CYCLING | `aircon_power.cpp`：既定OFFの低負荷電力モデル。機器モデルを変更しない整理では残す |
| COIL_MOISTURE | `coil_boundary.h`：同じ制御条件で水分縮約と外側コイル計算の独立照合 |
| ROOM_CONDENSATION | `simulation_runner.cpp`、`coupled_solver_policy.cpp`：物理的な凝縮処理の有無と逐次参照の比較 |

残る切替は実装と回帰試験で使用中。機器モデルの変更や独立比較経路の喪失を避けるため、名称変更だけの整理や無条件の削除は行わない。

## ダクト能力制約の指定

比較時は `COUPLING=auto_hvac`（または `newton_hvac`）と `HVAC_CONSTRAINTS=1` を併用し、次の表から1つ選ぶ。接頭辞は省略した。実際の制約適用には対象機器・湿度計算などの条件も必要になる。

| DUCT_NEWTON | 風量のNewton連成 | 能力上限の比較対象 |
|---|---|---|
| `0` | 無効 | なし |
| `1` | 有効 | なし |
| `heating` | 有効 | 暖房 |
| `cooling` | 有効 | 冷房 |
| `both` | 有効 | 暖房と冷房 |

### 旧設定からの移行

旧 `MOIST_PT=0` は `COUPLING=moist_sequential` に統合した。旧 `MOIST_PT=newton_moist_coupled` は未指定と同じなので不要。両方を指定していた場合、旧 `COUPLING` の優先を維持する。比較ツールは旧 .mode を変換し、旧バイナリには従来の設定を渡す。ソルバは旧 MOIST_PT を読み取らない。

ソルバは `DUCT_HEATING_LIMIT`、`DUCT_COOLING_LIMIT`、`DUCT_EARLY_STOP` を読み取らない。以前の `DUCT_NEWTON=1` と能力上限の組合せは上表の `heating`、`cooling`、`both` に置き換える。旧上限フラグだけで標準制御を解除していた場合は `DUCT_NEWTON=0` を使う。

比較ツールは保存済みの旧上限指定を読込時に変換し、両版に同じ指定を渡す。ダクト能力比較には両版とも #967 以降を使う。旧版固有の早期棄却を指定した記録（`DUCT_EARLY_STOP=1`）は明示的にエラーとする。再現には当時のソルバと比較ツールを使う。

## 標準機能の解除と試験機能の指定

ダクトの標準制御は 接頭辞 VTSIMNX_BETA_ に続く `COUPLING`、`HVAC_CONSTRAINTS`、`DUCT_NEWTON` がすべて未設定の場合に適用する。`COUPLING=moist_sequential` は機器制御に対して未設定と同じ。その他の明示指定は実験用の組合せに移る。標準のダクト制御だけを解除する指定は `VTSIMNX_BETA_DUCT_NEWTON=0`。低負荷電力は未設定時OFF。湿りコイルの連成は、単一ダクト冷房で未設定時ON（v2.6.0 までは OFF）。最低速度探索の既定値は湿り空気方式と顕熱方式で異なる。

| 変数 | 値・適用範囲 |
|---|---|
| `VTSIMNX_BETA_COUPLING` | 0 / newton / newton_direct / newton_hvac / auto_hvac / sequential_hvac / newton_moist_coupled / moist_sequential。未設定なら小規模非空調で直接Newton、対象空調で解法のみ自動選択。0は従来法。詳しくは [auto_hvac](auto_hvac.md) |
| 同上の `moist_sequential` | 湿り空気方式または湿度依存密度の質量収支で縮約PTXを試さず、標準の機器制御のまま逐次法で比較する。その他の条件では未指定と同じ。 |
| `VTSIMNX_BETA_HVAC_CONSTRAINTS` | 未指定または厳密に `1` のとき直接還気の能力制約を有効化。湿度制御の連成は `1` のみ。湿度優先の冷房回路の候補判定では、空文字や `0` を含め指定の有無を確認する。ダクトの標準制御条件は上記参照 |
| `VTSIMNX_BETA_DUCT_NEWTON` | [未指定時の標準条件と試験時の併用設定](hvac_constraints.md#duct-newton)。0でダクトの標準変更を解除 |
| `VTSIMNX_BETA_DUCT_MIN_SPEED` | ダクト冷房能力制限が有効な場合に限る。湿り空気方式の単一ダクト冷房では最低速度での再試行と送風候補を既定で使用。0 で両方無効。顕熱方式の最低速度探索は従来どおり 1 で有効 |
| 同上の `moist_restart`（湿り方式のみ）または `restart`（顕熱の最低速度も有効） | 湿り空気方式の単一ダクト暖房で、停止候補を解いた後に最低速度で再試行。既定OFF。ダクトの暖冷房能力制限が有効で、DUCT_MIN_SPEED が無効化されていない場合のみ |
| `VTSIMNX_BETA_DUCT_CYCLING` | 1: 低負荷電力モデル（物理モデルの変更） |
| `VTSIMNX_DUCT_COOLING_EXTRAPOLATION_MAX_C` | 研究用。ダクト冷房の吸込温度が35℃を超えたときに外挿を許す上限 [℃]。既定は外挿なし。機器の保証範囲を変更する設定ではない。 |
| `VTSIMNX_BETA_COIL_MOISTURE` | 顕熱方式の単一ダクト機と個別空調（吸込室と制御室が同じRAC・CRIEPI）で湿りコイルの吹出湿度と還気の水分収支を同時に解く。未設定なら有効（#829）。適用できない状態は外側のコイル計算で扱う。1 以外の値（0、空文字など）を指定すると無効 |
| `VTSIMNX_BETA_ROOM_CONDENSATION` | 温湿度計算で室内凝縮・表面結露を標準有効（湿り空気方式を含む）。0で解除。1は解法の自動選択を抑止。未指定は解法の自動選択を許可。空文字を含む1以外の明示値は解除 |

各機能の対象・併用条件・収支・注意事項は [hvac_constraints](hvac_constraints.md) を参照。`VTSIMNX_BETA_COUPLING` 未設定時に選ばれる解法と適用条件は[解法の自動選択](auto_hvac.md#1-選ばれる解法)にまとめている。値を指定しただけで、全ケースに適用されるわけではない。

## 解法の選択と機器の比較条件

[TrialMode](../solver/core/trial_mode.h) は同じ名前を二つの場面で解釈する。解法には[自動選択後の候補](../solver/core/coupled_solver_policy.cpp)を渡す。機器の比較条件には利用者が明示した値だけを渡す。たとえば標準設定で自動的に `auto_hvac` が選ばれても、同名の環境変数値を明示したことにはならない。

| モード名 | 連成Newtonの候補 | 空調負荷の比較対象 | 明示設定でダクト能力制約を併用できるモード |
|---|---|---|---|
| `auto_hvac` | 自動選択 | はい | はい |
| `newton_hvac` | はい | はい | はい |
| `sequential_hvac` | いいえ | はい | いいえ |
| `newton_moist_coupled` | はい | いいえ | いいえ |

最後の列はモード名の条件だけを示す。実際の制約適用には上表の個別スイッチと機器条件も必要になる。`moist_sequential` は機器の比較条件を変更しない。従来の `newton` と `newton_direct` はそれぞれ通常Newtonと直接法を使うNewtonの候補として扱う。

[DuctOptions](../solver/aircon/hvac_options.h) は解法名（moist_sequential を除く）、空調制約、ダクトNewtonの3項目がすべて未設定なら標準の風量制御と能力制約を有効にする。空文字も明示指定に含む。明示指定時は空調負荷を扱うモードで風量を補正し、空調制約が有効なら風量を連成する。さらにダクトNewtonが有効で、表の最後の列が「はい」の場合に暖冷房別の能力制約を参照する。暖房は湿度計算なしでも能力を制限できる。冷房では潜熱負荷を評価するため、連成時の能力制約と逐次法のダクト冷房の再判定に湿度計算を必要とする。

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
- `klu_available`: 旧出力との互換性のため残す項目（常に false）。
- `coupling_default_policy`: 環境変数未設定時の連成試行方針（`newton_small_dry_or_passive_moist`）。実際の試行・採用はログで確認する。
- `fan_ratio_tolerance`: 最終ファン曲線の速度比に対する基本許容幅（実風量の一致判定や温度・湿度等の許容値は別）。
- `fan_trial_ratio_tolerance`: 増風予測・速度候補切替の判定幅。最終収束許容幅とは別。
- `environment`: 上記の許可リストだけを記録。未設定は null、空文字は空文字のまま記録。入力条件によって機能が適用されたかどうかはログ・診断を参照。

APIキーなどは列挙・記録しない。コミット情報のない配布物や dirty ビルドではコミットだけで実行ファイルの同一性を保証できないため、研究では入力とバイナリのSHA-256も保存する。
