# C++テストカタログ（具体例つき）

このドキュメントは `engine/solver/tests_cpp` の主要テストについて、  
「何を検証しているか」「どんな具体ケースで検証しているか」「何を合格基準にしているか」をまとめた一覧です。

## 1. 使い方

- 単体実行例（1本）:
  - `cmake --build engine/build-solver --target vtsimnx_solver_cpp_test_acmodel_core -j4`
  - `engine/build/vtsimnx_solver_cpp_test_acmodel_core`
- まとめて実行:
  - `ctest --test-dir engine/build-solver -j1 --output-on-failure`

## 2. テスト一覧（要点）

### 2.1 流体・換気コア

- `vtsimnx_solver_cpp_test_flow_math`
  - 検証内容: 開口/隙間/固定流量/ファンの流量式とヤコビアン整合
  - 具体例:
    - `simple_opening` で `Q(-dp) = -Q(dp)`（奇関数性）
    - `gap (n=1)` で `Q=a*dp` の線形一致
    - `fan` でしきい値近傍を含む複数 `dp` 点で解析ヤコビアンと数値微分一致
  - 合格基準: 各点で許容誤差内（例: `1e-6` など）

- `vtsimnx_solver_cpp_test_fan_jacobian_sweep`
  - 検証内容: ファンヤコビアンのランダムスイープ回帰
  - 具体例:
    - 乱数で `p_max, p1, q_max, q1` を50ケース生成
    - 1ケース12点（しきい値近傍 + 広域）で解析ヤコビアンと数値微分比較
  - 合格基準: すべての点で差が `2e-3` 以内

- `vtsimnx_solver_cpp_test_pressure_constraints`
  - 検証内容: Ceres制約（残差/Jacobian）の符号・微分正当性
  - 具体例:
    - 2ノード1枝（A-B）の流量収支で、A残差は `-Q`、B残差は `+Q`
    - `SoftAnchorConstraint` の勾配が重みと一致
    - 欠損ノード指定時は残差/Jacobianがゼロ
  - 合格基準: 解析式と数値微分が許容誤差内で一致

- `vtsimnx_solver_cpp_test_vent_parallel_branch_flow_rates`
  - 検証内容: 並列枝の流量が枝ごとに保持されること
  - 具体例:
    - A->B 並列2枝で係数 `a` を変える（0.01 / 0.02）
    - 差圧100Pa時に2枝の `flow_rate` が別値になることを確認
  - 合格基準: 各枝の `flow_rate` が `calculateUnifiedFlow` 再計算値に一致

- `vtsimnx_solver_cpp_test_vent_mass_balance_diagnostics`
  - 検証内容: 診断用の風上 ρ(T) 質量収支（`computeUpwindMassBalanceDiagnostics`）
  - 具体例:
    - 同じノード対の逆向き並列枝で、枝ごとに風上密度を選ぶ
    - 固定圧境界を除外し、枝流量の欠落を `complete=false` で返す
    - 外0℃/室40℃などの単室煙突効果を解き、体積収支は許容値内のまま相対質量不釣合いが 2ΔT/(T_in+T_out) になる
  - 合格基準: 解析値と一致し、診断で圧力を書き換えない

- `vtsimnx_solver_cpp_test_wind_pressure_continuation`
  - 検証内容: 外壁風圧継続の履歴・補間・復元・インスタンス分離
  - 具体例:
    - 通常合格は継続せず `pressure_solve_calls==1`
    - 履歴なし・同一風圧では継続しない
    - N=8 で目標到達時だけ履歴を更新し、最終段だけ refine
    - 全段失敗時は風圧・室圧初期値を呼び出し前に戻す
    - 別 `VentilationNetwork` は履歴を共有しない
  - 合格基準: 上記の受理/復元/メトリクスが一致

### 2.2 パーサ/入力バリデーション

- `vtsimnx_solver_cpp_test_parser_thermal_branches`
  - 検証内容: `response_conduction` 必須項目/係数長整合
  - 具体例:
    - `area` 欠損で例外
    - `resp_a_src` と `resp_b_src` 長さ不一致で例外
    - 正常データで係数配列が期待どおりにパース
  - 合格基準: 異常系は例外、正常系は値一致

- `vtsimnx_solver_cpp_test_parser_branches_validation`
  - 検証内容: branch `key` 必須、重複禁止、`enable` 互換
  - 具体例:
    - `ventilation_branches` の `key` 欠損で例外
    - 重複 `key` で例外
    - `enable` が bool/配列/未指定（デフォルトtrue）を時刻別に確認
  - 合格基準: 期待どおりに throw / 非throw

- `vtsimnx_solver_cpp_test_parser_nodes_mode`
  - 検証内容: `nodes[].mode` の後方互換（数値→文字列）
  - 具体例:
    - `mode: 1` -> `HEATING`
    - `mode: [0,1,2,3]` の時刻参照
    - 混在配列（`"OFF"`, `3`）の変換
    - 不正コード `9` で例外
  - 合格基準: 変換結果文字列が期待値

- `vtsimnx_solver_cpp_test_parser_nodes_required`
  - 検証内容: node の必須キー検証
  - 具体例: `key` 欠損、`type` 欠損をそれぞれ例外確認
  - 合格基準: 必須欠損時に必ず例外

### 2.3 熱計算・ネットワーク連成

- `vtsimnx_solver_cpp_test_thermal_linear_utils`
  - 検証内容: 係数行インデックス変換・対称パターン判定
  - 具体例:
    - `RowIndexMap` で `cols={0,2,5,9,...}` の逆引き
    - 対称/非対称の疎パターン判定
  - 合格基準: 逆引きインデックス一致、真偽一致

- `vtsimnx_solver_cpp_test_thermal_direct_cache`
  - 検証内容: 直接法ソルバのキャッシュ有効化/無効化
  - 具体例:
    - 1回目 `fullBuild + solveFull`
    - 同条件2回目 `rhsOnlyBuild + solveCached`
    - エアコンON/OFF切替や移流流量変更で再び `fullBuild`
  - 合格基準: 統計カウンタ遷移が期待どおり

- `vtsimnx_solver_cpp_test_thermal_direct_lu_fallback`
  - 検証内容: Cholesky 解の残差が大きいときの LU（KLU）への切り替え
  - 具体例:
    - Cholesky で解けた直後（LU 未分解）に、キャッシュ再利用の Cholesky 解が大残差 → LU をその場で分解して解く
    - 最初の求解経路の同じ切り替え
    - 値だけ変わった行列は前回のピボット順で分解し直し、その順序で条件が悪いときはピボット選択からやり直す（KLU）
  - 合格基準: 失敗せず `LU(cached-fallback)` / `LU(fallback)`（KLU 有効時は `KLU(...)`）、解が厳密解と一致

- `vtsimnx_solver_cpp_test_thermal_constant_rows`
  - 検証内容: 係数が一定の行（壁体内部など）の組立を省いても、全行を組み立てた場合と同じになること
  - 具体例:
    - 風量・既知温度・発熱・応答係数の履歴・枝の有効無効・空調の ON/OFF・絶対湿度を順に変え、毎回新しく組み立てた場合と比べる（乾き空気・湿り空気エンタルピーの両方）
  - 合格基準: 行列と右辺が完全一致、温度差 1e-10 K 未満、一定とみなす行は壁体の行だけ

- `vtsimnx_solver_cpp_test_thermal_acceptance_defect`
  - 検証内容: 採用状態の熱収支の受理（`validateCurrentState`）を、対角係数で正規化した温度欠損 [K] で判定すること
  - 具体例:
    - G=10 W/K の1節点で、熱計算後に熱源が 5e-6 W 動く → 5e-7 K ≤ 1e-6 K で受理（W の絶対値 1e-6 では不合格だった）
    - 5e-5 W → 5e-6 K で不合格、欠損値を返す
  - 合格基準: 合否と欠損値が一致

- `vtsimnx_solver_cpp_test_thermal_deferred_breakdown`
  - 検証内容: 熱流の内訳（`heat_rate` / `current_q_*`）を採用状態の検査（`validateCurrentState`）でだけ確定すること（#201）
  - 具体例:
    - 空調・伝導・対流・放射・移流・応答係数壁を持つ網で、内訳を遅らせた熱計算（`setDeferHeatBreakdown(true)`）と通常の熱計算を比べる
    - 反復中: 収支（RMSE / max）、`required_heat_w`、温度は通常と bit 一致し、各 edge の `heat_rate` は更新されない
    - 採用状態の検査後: 全 edge の `heat_rate` / `current_q_src` / `current_q_tgt` が通常の熱計算と bit 一致する
  - 合格基準: 上記がすべて bit 一致

- `vtsimnx_solver_cpp_test_thermal_advection_sign`
  - 検証内容: 負流量時の移流符号整合
  - 具体例:
    - `A->B` で `flow<0` と `B->A` で `flow>0` の等価ケース比較
    - 収支RMSEが双方ゼロかつ一致
  - 合格基準: RMSE 0 近傍（`1e-8`以内）

- `vtsimnx_solver_cpp_test_network_rebuild`
  - 検証内容: `buildFromData` の再実行で重複蓄積しないこと
  - 具体例:
    - Ventilation/Thermal を2回連続構築して node/edge 数が不変
    - 重複 source-target の移流枝で flow_rate が枝ごとに保持
  - 合格基準: ノード数・枝数・flow_rate が期待どおり

- `vtsimnx_solver_cpp_test_transport_humidity_concentration`
  - 検証内容: 湿度/濃度1ステップ更新
  - 具体例:
    - 湿度: implicit更新式  
      `x_{n+1} = (x_n + a*x_src)/(1+a)` と一致確認
    - 濃度: 崩壊項のみ  
      `c(t+dt) = c(t) * exp(-beta*dt)` と一致確認
    - 濃度: 沈着なし/あり（`beta=0` / `beta>0`）で既知解一致
    - 濃度: `eta` 付き流入（`q*(1-eta)`）と符号付き流量（`q<0` 逆流）を既知解で検証
  - 合格基準: 数式ベース期待値と高精度一致

- `vtsimnx_solver_cpp_test_concentration_exponential`
  - 検証内容: 濃度の指数積分（`transport::concentration_exp`）
  - 具体例:
    - 単室（給排気・沈着・外気濃度）が解析解と一致（密行列・Krylov 法の両方）
    - 閉鎖二室（50・100 m³、相互 50 m³/h）の1時間後が `1000/3 + 2000/3 e^{-1.5}` と一致し、総量を保存
    - 換気回路網らしい Metzler 行列（40・200 節点）で、Krylov 法と密行列の指数が相対 1e-9 で一致し、非負
  - 合格基準: 解析解・密行列の結果と一致

- `vtsimnx_solver_cpp_test_core_physics_known_solutions`
  - 検証内容: `core/ventilation`・`core/thermal`・`core/humidity` の既知解照合
  - 具体例:
    - 換気: 1室2開口（対称・等温・同一高さ）で室圧が境界圧の中点になること
    - 熱: 1室2境界の定常伝熱で `T=(k1*T1+k2*T2)/(k1+k2)` に一致すること
    - 湿気: 1ステップ implicit 解 `x_{n+1}=(x_n+a*x_src)/(1+a)`（`a=dt*q/V`）に一致すること
  - 合格基準: 解析解と許容差内で一致し、質量/収支が崩れない

### 2.4 空調モデル・制御・アプリ

- `vtsimnx_solver_cpp_test_refrigerant_calculator`
  - 検証内容: 冷媒物性・理論効率の単調性/回帰
  - 具体例:
    - 飽和圧の温度単調増加
    - 理論暖房効率が温度リフト増加で低下
    - 代表固定値（`p_sat(-20C)` など）の数値回帰
  - 合格基準: 単調性成立、固定値が許容差内

- `vtsimnx_solver_cpp_test_room_ac_catalog_cop`
  - 検証内容: 畳数別カタログ `catalog_2026.csv` 18機種の JIS 条件 COP を、カタログ値・RAC・CRIEPI で固定（issue #147）
  - 具体例:
    - CRIEPI（風量のある B社）: 同定点 min/rtd/max でカタログ COP の ±1% 以内
    - RAC: `Q.max` を超える入力で電力が増えない（内部の最大出力で頭打ち）
    - 全値を `docs/records/validation/room_ac_catalog_cop_2026-12-14.json` と照合
  - 合格基準: RAC は絶対差 2e-3、CRIEPI は相対 1% 以内。`VTSIMNX_WRITE_ROOM_AC_COP_RECORD=<path>` で JSON を作り直す

- `vtsimnx_solver_cpp_test_acmodel_core`
  - 検証内容: `CRIEPI/RAC/DUCT_CENTRAL` の回帰
  - 具体例:
    - CRIEPI: JIS点で `power` が仕様値近傍
    - RAC: 参照データ（抜粋/全件）との統計誤差監視
    - DUCT_CENTRAL: 暖房/冷房代表点で  
      送風機・圧縮機・合計を個別回帰、`V_outer` 分離、デフロスト境界、`V_vent=0`同値
    - RAC / DUCT_CENTRAL: JIS 定格点の COP がカタログ COP と異なる理由を恒等関係で固定（issue #127）。
      RAC は `Q=補正比×Q.rtd` で `P.rtd`、DUCT_CENTRAL は `V_dsgn=V_rtd` の仕様でカタログ COP を返すこと
  - 合格基準: 各回帰値・統計閾値・境界条件を満たす

空調のテストは本体の分割（#158）に合わせて 5 本に分けている。共通の判定関数・偽 COP モデル・2 台の空調フィクスチャは `tests_cpp/aircon_test_support.h` にある。

- `vtsimnx_solver_cpp_test_aircon_controller`
  - 検証内容: 制御キー、ON/OFF ゲート、プリセット、時間段階の状態、必要熱量
  - 具体例:
    - 逆順に登録しても `getAirconKeys()` は昇順。IDEAL（モデルなし）も制御キーに入る
    - 同じ `set_node` を複数機器が制御する入力は `initializeModels` で拒否
    - ON/OFF の `min_process` ホールドも 1.2 倍で入り、一度入ったらその時間ステップの終わりまで維持する
    - 時間段階の探索状態: ノード reset は `aircon_step = {}` で ON/mode を残し、copy は `aircon_step` 代入と運転状態 6 項。湿度風量候補の trial 復元は humidityAirflowSearch を残す。clearTimestep は構造体の既定値に戻す
    - 吹出湿度の歩幅（`SupplyHumidityStep`）: 残差が毎回 0.75 倍にしか縮まない境界でも 3 回以内で同じ解に着くこと。処理領域の境を越えたら、その時間段階では残差の幅までに抑えること。設定候補が変われば傾きを使わないこと
    - `set_node` が存在しなければ例外。`applyPreset` はモード継続時に前ステップの ON/OFF を維持
    - 熱ソルバが `required_heat_w` を符号付き処理熱量として書く
  - 合格基準: ON/OFF 判定・状態遷移が期待どおり

- `vtsimnx_solver_cpp_test_aircon_capacity`
  - 検証内容: 能力超過時の設定温度補正と bracket 探索
  - 具体例:
    - 過負荷時に `current_pre_temp` が補正されること（`Q.max` が無ければ `Q.rtd`、最後に `Q.mid`）
    - 処理熱量が上限の数倍でも、入口・設定・風量からの見積が上限以内なら設定温度を下げない
    - bracket の収束・中点移動・最終検証・未解決時の例外
  - 合格基準: 補正方向と bracket の状態が期待どおり

- `vtsimnx_solver_cpp_test_aircon_airflow`
  - 検証内容: 暖房ファン速度探索、DUCT_CENTRAL 風量補正、処理風量
  - 具体例:
    - DUCT_CENTRAL で処理熱量に応じて `fixed_flow` が `Q/Q.rtd * V_inner.dsgn` に補正されること
    - ファン速度の割線法: 負荷と風量の関係が直線なら 2 回目の更新で解に着き、ファン枝へ適用しても数回で同じ解になること。残差が増えたとき・最低処理の保持が切り替わったときは中点へ戻り、速度比は 0〜1 に収まること
    - 還気と吹出が同じ風量・同じ循環向きになること（`in == out` でも吹出を逆符号にしない）
    - 設定維持中は `|required_heat_w|` 基準。負荷 0 なら風量 0、定格以上なら `V_dsgn`、`Q_max` で頭打ち
    - 室負荷が無い設定固定と、能力制限中・未達は `Q_max` 基準で、再呼び出しで 0 へ縮小しないこと
    - `min_process` のすぐ上の負荷（771 W と 844 W）は同じ最低風量にする
    - ホールド中の 963 W および 1254 W は最低風量のまま。ホールドしていない 1254 W は線形
    - 未達風量は 19.4°C で `Q_max` に入り、19.7°C では維持、設定到達で `|Qreq|` に戻る
    - 処理熱が上限の 0.5 W 超過では能力探索しない
    - 温度優先 DUCT_CENTRAL の逆モード吹出検出: 暖房の冷吹出・冷房の熱吹出だけを機器キーで返し、過熱暖房・停止・湿度優先・能力制限・RAC・`calc_t=false`・NaN・無効枝は空文字
  - 合格基準: 風量・ファン特性・補正方向が期待どおり

- `vtsimnx_solver_cpp_test_aircon_latent`
  - 検証内容: 潜熱手法、コイル除湿、飽和制約
  - 具体例:
    - 露点境界で潜熱が 0 から連続に立ち上がる。吹出は過飽和にならない
  - 合格基準: 水収支・飽和・連続性が期待どおり

- `vtsimnx_solver_cpp_test_aircon_power`
  - 検証内容: 電力・COP と処理熱量
  - 具体例:
    - OFF機器は `power=0`、ONのみ `estimateCOP` 呼び出し
    - `AUTO` モードで `indoorTemp` と `airconTemp` の関係から `cooling/heating` が分岐
    - `coil_aoaf` で `Ao` 変更時に `Q_L` 変化
    - `in_node` 不正時は `AirconPowerFailed` で止め、正しい機器だけ `estimateCOP` を呼ぶ
  - 合格基準: 呼び出し回数・値が期待どおり

- `vtsimnx_solver_cpp_test_app_smoke`
  - 検証内容: `runVtsimnxSolverApp` の最小E2E
  - 具体例:
    - 最小入力で `status=ok`、`artifact_dir` と `schema.json` 生成
    - 2ステップケースで `applyPreset` ログが毎ステップ出ることを確認
  - 合格基準: 返り値0、出力JSON/成果物/ログ条件を満たす

## 3. 分岐の多い箇所のカバレッジ計測（Issue #171）

圧力フォールバック・空調能力制限・熱 LU fallback など、分岐が多いモジュールが
フォーカス CTest で通過しているかを gcov/gcovr で測ります。

```bash
bash engine/scripts/measure_focus_coverage.sh
```

- CMake: `-DVTSIMNX_ENABLE_COVERAGE=ON`（sanitizer と併用不可）
- 対象ソース: `pressure_solver_fallback*.cpp`, `aircon_capacity.cpp`, `thermal_direct_solve.cpp`
- 実行テスト: `pressure_acceptance_coupling` / `pressure_sparse_blocks` / `pressure_solver_safety` /
  `thermal_direct_lu_fallback` / `aircon_controller` / `aircon_capacity` / `simulation_control_flow`
- 合否: 各対象ファイルの実行行数が 0 より大きいこと（割合の下限は設けない）
- 参考スナップショット: `engine/docs/internal/focus_coverage_baseline.json`
- CI: `cpp-focus-coverage` ジョブが `main` への push 時にレポートを artifact に保存（PR では `engine/scripts/` か `ci.yml` を変えたときだけ走る）

## 4. DUCT_CENTRAL詳細への導線

- DUCT_CENTRAL 実装/回帰の詳細は `docs/duct_central_model_validation.md` を参照。
