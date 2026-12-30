# 第二章 Python モジュール

対象 commit・版・確認日は[第一章](01_general.md)に同じ。文書版：本文初稿 0.4（第一章の注記を参照）。\
[全体目次](README.md)

## 1. 適用範囲及び構成

Python モジュールは入力データの作成、環境条件の補助計算、実行要求、結果復元を行う。C++ の物理ソルバをクライアント内で実行するものではない。

| モジュール | 主な処理 | 入出力の受渡し |
|---|---|---|
| archenv | 湿り空気、太陽位置、日射・日影、風、夜間放射、地盤温度、快適性 | 数値・配列・DataFrame → 境界条件又は評価値 |
| schedule | 空調、風量、顕熱、発湿等のスケジュール | 生活条件等 → 時系列 |
| materials | 材料テーブル | 材料情報 → 物性値 |
| utils | JSON 化、ファイル入出力等 | Python オブジェクト ↔ 保存用データ |
| run_calc | HTTP 実行及び結果コンテナ | raw 入力 → CalcRunResult 又は dict |
| run_many | 複数条件の並列実行 | {名前: raw 入力} → 終わった順の CaseResult |
| artifacts | manifest・schema・数値系列取得と復元 | bytes → DataFrame |
| units | フィールド・系列の単位表 | 名前 → 単位文字列 |
| envelope_rating（`vt.envelope_performance`） | 住宅の外皮性能（UA、ηAC、ηAH、部位別内訳）。窓の U・η を仕様から解決 | 面の入力と評価条件 → 指標と内訳 |
| models.standard_house（`vt.standard_house`） | 標準住宅の部位・等級4～7・床断熱／基礎断熱・隙間換気回路のカタログ | 条件 → raw JSON の部品 |

公開面の安定性は [api_stability.py](../../vtsimnx/api_stability.py) と [public_api.md](../public_api.md)による。各補助関数の詳細係数までの転記は本初稿の残作業として管理する。

## 2. run_calc の入力と戻り値

| 引数 | 型・既定値 | 処理 |
|---|---|---|
| base_url | str、必須 | engine の基準 URL |
| config_json | dict / str / Path、必須 | dict 又は JSON・JSON.gz ファイル |
| as_result | None（解決後 True） | True は CalcRunResult、False はレスポンス dict |
| with_dataframes | None | as_result の旧別名。矛盾する同時指定は ValueError |
| raise_on_error | False | 結果コンテナの系列・ログ取得失敗を例外にするか |
| compress_request | True | 要求の圧縮 |
| timeout | 600.0 s | 通信・非同期完了待ちの上限 |
| api_key | None | 認証キー。None なら環境変数 VTSIMNX_API_KEY（空なら認証なし）。結果コンテナの系列取得にも用いる |
| use_legacy_run | False | False：/runs、True：/run |
| poll_interval | 1.0 s | 非同期実行の照会間隔の上限。間隔は経過時間の2%（下限0.1 s）とし、短い計算の待ち時間を減らす |
| request_output_path | None | 指定時、送信前の正規化済み config を保存 |
| output_path | None | 指定時、API レスポンスを保存 |

入力辞書を deepcopy し、時刻正規化、JSON 互換化の順に処理する。送信 payload は {"config": 正規化済み辞書} とする。同じ時系列が2回以上現れ、接続先の GET /version の input_features に series_refs があるときは、[第三章 §6.1](03_raw_json.md#61-時系列の共有) の形にまとめて送る。確認できない接続先には、まとめずに送る。request_output_path に保存するのは外側の config 包装を含まない辞書である。

timeout は物理計算の Δt 又は反復上限を変更しない。

run_many は、各条件を run_calc と同じ手順で送り、終わった順に CaseResult（name、result、error）を返す。条件の間で状態を共有しないので、結果は1件ずつ計算した場合と同じである。1条件の失敗は error に入れ、ほかの条件を続ける。呼び出し側が途中で反復をやめたときは、この呼出しで作成した計算だけを取り消す。同時に計算する数はサーバーの設定で決まる。

simulation.warmup を指定した計算では、結果系列の先頭の助走行を落としてから DataFrame を返す。行数はサーバー出力の warmup（steps 等）を優先し、無ければ送信した config の warmup.start・steps・eval_length から求める。系列長が評価期間と助走の和に一致しない場合は落とさない。wait_for_run で再開した結果もサーバー出力の warmup を用い、期間情報を持たない旧結果では全行を返す。助走行を落とした後は評価期間の index を付け直す。結果の dataframes プロパティは取得済みの系列だけを返す。未取得系列は get_series_df 等で取得する。

## 3. JSON 互換化

| Python の値 | 変換先 |
|---|---|
| None、bool、int、str、有限 float | その値 |
| 配列・Series・DataFrame・ndarray の要素である float の NaN・±Inf | None（JSON の null） |
| 辞書の値など、単独の float の NaN・±Inf | ValueError。キーの位置を示す。未指定と区別できないため null にしない |
| datetime、date | ISO 文字列 |
| Path | パス文字列 |
| Series、Index、ndarray、tuple | 配列（要素を再帰変換） |
| DataFrame | 列名 → 値配列の辞書（行 index を含めない） |
| pandas の NaT | None（JSON の null）。datetime 判定より前に判定する |
| numpy scalar | Python scalar にして再帰変換 |
| dict | キーを str にし、値を再帰変換 |
| 対応しない型 | TypeError |

null への変換は、そのフィールドで欠損値が許可されることを保証しない。後段の検証条件を適用する。pd.NaT は datetime の ISO 文字列化より前に null とする（2026-11-23、`ec8d3a1`）。Series・DataFrame 内の NaT も要素ごとの再帰で null になる。

## 4. 時刻正規化

simulation.index が dict の場合はこの関数では変更しない。DatetimeIndex 又は datetime 配列は start、end、timestep、length の辞書にする。間隔が一定でない場合は ValueError とする。1点の場合は時間刻みを推定できないため ValueError とし、正の時間刻みを明示した辞書を用いる。

タイムゾーン付きの時刻は tz_localize(None) により現地時刻を保持した naive 時刻へ変換する。JST の 1 月 1 日 0 時は同日 0 時として扱う。一定の時間刻みで計算するため、夏時間等で UTC オフセットが変わる時刻列は拒否する。時刻同士の差を取り、格納精度（s、ms、us、ns）に依存せず秒に換算する。2点以上の時刻列は単調増加かつ等間隔とし、先頭時刻と間隔が整数秒で表せない場合は丸めずに拒否する。地盤温度も同じ時刻差を使い、秒未満の間隔も保持する。

壁の表面初期温度には、壁の両端に指定された節点の初期温度をそれぞれ用いる。室名中のハイフンは名前の一部として扱う。中間層は始点側の初期温度を用いる。

PMV の調節発汗による潜熱損失は $`0.42 \max(0, M-W-58.15)`$ W/m² とする。 $M$ は代謝量を W/m² に換算した値、 $W$ は外部仕事（W/m²）である。皮膚からの水蒸気拡散は別に計算する。着衣表面温度は皮膚温度相当値・気温・平均放射温度の最小値と最大値で挟んだ熱収支を二分法で解く。許容値は1e-6 K、最大100回。収束しない途中値は返さない（Python/C++共通）。

## 5. 補助計算と入力の接続

湿度比関数の戻り値を nodes[].x に、風圧を固定境界の p に、面別の日射・夜間放射を surfaces の対応項目に、発熱・発湿の系列を対応する発生源に渡す。風圧の16方位入力では0を無風、16を北とする。風向0・正の風速は警告し、既定では方向別風圧を評価せず0とする。風向に依存しない水平面風圧は元の風速で算定する。0を北とする16方位規約を確認できる場合のみ `zero_is_north=True` を指定する。[風圧の機能ガイド](../archenv_comfort_nocturnal_wind_usage.md)を参照。API の出力単位を変換してから渡し、変数名だけで単位を判断しない。スケジュールの 8760 要素と simulation.index.length は一致させる。うるう年等で長さを変える場合は各関数の対応を別途確認する。

## 6. 出力、例外及び照合例

CalcRunResult は系列を遅延取得する。raise_on_error=False では取得失敗を errors に記録し None を返す経路がある。計算送信自体の例外が全て None に変わるわけではない。

照合例：Series([1,2]) → [1,2]、DataFrame({"a":[1,2]}) → {"a":[1,2]}、風量 360 m³/h → 入力 vol=0.1 m³/s。

根拠：[run_calc.py](../../vtsimnx/run_calc/run_calc.py)、[jsonable.py](../../vtsimnx/utils/jsonable.py)、[_index.py](../../vtsimnx/run_calc/_index.py)。
SPEC-02-001：入力のコピーと正規化順。SPEC-02-002：時刻変換。検証記録は第十四章。
2026-09-17：クライアント契約とモジュールの役割を初稿化。
2026-12-05（0.3）：外皮性能・標準住宅モジュール、NaT の null 化、助走行の除去を追記。
2026-12-12（0.4）：対象 commit と照合し、他章の改訂に関係する記述を修正。
2026-12-25：§3 の非有限値の扱いを、2026-12-13（`d6545fb`）からの現行の動作へ修正。
2026-12-26：poll_interval を固定間隔から上限へ変更。繰り返し現れる時系列をまとめて送る処理を追加。
2026-12-26：run_many を追加。
