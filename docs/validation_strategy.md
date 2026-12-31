# validation strategy

このドキュメントは、`vtsimnx` の検証方針を公開するためのページです。
目的は、実装検証（verification：定めた式を正しく解くか）と妥当性確認（validation：目的とする実現象を十分に再現するか）の根拠と限界を明確にすることである。回帰一致、数値収束、実測一致はそれぞれ異なる証拠であり、相互に代替できない。

## 湿度制御の年間回帰試験

Release ビルド後にリポジトリ直下で実行する。東京を模した合成気象で発停や乾湿境界を繰り返し通過させる。東京実気象の年間32条件と湿度優先500時間×8条件も別途比較する。

```bash
PYTHONPATH=.:engine python -m scripts.verify_humidity_annual
```

- [#1018](https://github.com/iguchi-lab/vtsimnx/issues/1018) は `--house ac4` で個別4台・湿度優先・ideal_coil を検査する。複数室の干渉で送風時の設定温度探索が片端に偏る例を含む。
- [#1019](https://github.com/iguchi-lab/vtsimnx/issues/1019) は `--house duct` で全館05P・温湿度同時制御を検査する。顕熱・RH60%・24℃固定は #1002 の前後で同じ入力の成否が変わった回帰例である。

各住宅で室温連動発熱の設定RH 50・55・60%を顕熱、湿り空気の両方式で解く。24℃固定は顕熱で個別55%・全館60%、湿り空気で両住宅60%を追加する。計16条件について助走408時間を含む9,168時刻の完走を確認する。後続の出力は本計算期間の室熱収支（W）、水分収支（kg/s）、空気収支（kg/s）、冷房コイル収支（W）の最大絶対誤差の順。圧力を解かない個別空調でも指定流量による空気収支を確認する。能力上限、停止時負荷と個別冷房時の過冷却下限も検査する。設定湿度への到達は完走の判定に使わない。

## 検証ピラミッド

以下は検証の階層である。下位の項目ほど統合的な比較を扱うが、テスト数や実測検証の完了を示すものではない。

1. **単体テスト（unit）**
   - schema ヘルパ、serialization、artifact クライアント
   - 補助関数（solar/nocturnal/ground/schedule など）
2. **I/O・契約テスト**
   - `/run` リクエスト/レスポンス契約
   - artifact マニフェスト構造
3. **小規模基準ケース**
   - 単純な換気・熱回路での解析可能ケース
   - 数値安定性・収束挙動の確認
   - 公開 CI: `physics-regression`（Python E2E）および `cpp-solver`（C++ known solutions）
4. **数値回帰（regression）**
   - SimHeat / 既存ケースとの比較
   - RC法の過渡応答とU値指定
5. **実測比較ケース（将来拡張）**
   - 実測データとの比較検証
   - 公開可能な条件で再現可能な形に整理

## 小規模基準ケース（CI 対応）

| カテゴリ | CI ジョブ | テスト |
|----------|-----------|--------|
| 単室熱収支（RC golden + エネルギー残差 + 収束） | `physics-regression` | `tests_py/physics/test_thermal_balance.py` |
| RC法のU値指定 | `physics-regression` | 同上 |
| 複数室＋換気連成（流量収支） | `physics-regression` | `tests_py/physics/test_multiroom_vent.py` |
| 日射・夜間放射 | `physics-regression` | `tests_py/physics/test_solar_nocturnal.py` |
| 湿気応答・非負性・枝流束検査（Phase1） | `physics-regression` | `tests_py/physics/test_humidity_balance.py` |
| 濃度の非負性・枝流束検査 | `physics-regression` | `tests_py/physics/test_concentration_balance.py` |
| 空調 ON/OFF 境界 | `physics-regression` | `tests_py/physics/test_hvac_onoff.py` |
| 収束しにくい圧力網 | `physics-regression` | `tests_py/physics/test_stiff_pressure.py` |
| ゼロ容量・極端抵抗 | `physics-regression` | `tests_py/physics/test_extreme_params.py` |
| 圧力・温度の同時求解と逐次法の一致、独立の収支 | `physics-regression` | `tests_py/physics/test_dry_coupling_default.py` |
| 縮約 PTX（ダクト機、複数ダクト、暖冷房の混在、濃度） | `physics-regression` | `tests_py/physics/test_reduced_ptx_duct.py`、`test_reduced_ptx_multi_duct.py`、`test_ptx_mixed_fleet.py`、`test_ptx_concentration.py` |
| 湿度依存密度と乾き空気の輸送 | `physics-regression` | `tests_py/physics/test_moist_ventilation_density.py` |
| 質量流量収支と湿気の保存 | `physics-regression` | `tests_py/physics/test_vent_mass_balance.py` |
| 熱交換換気の熱・水分・質量の収支 | `physics-regression` | `tests_py/physics/test_hrv_mass_recovery.py` |
| 発湿・材料の吸放湿のエンタルピー | `physics-regression` | `tests_py/physics/test_vapour_source_enthalpy.py`、`test_material_enthalpy.py` |
| 弱い隙間・多数室の圧力 | `physics-regression` | `tests_py/physics/test_weak_pressure_gradient.py`、`test_sparse_pressure.py` |
| 時間刻み変更時の収束性 | `physics-regression` | `tests_py/physics/test_timestep_convergence.py` |
| 換気・熱・湿度の解析解（関数単位） | `cpp-solver` | `vtsimnx_solver_cpp_test_core_physics_known_solutions` |

ローカル実行例:

```bash
cd engine
python -m pytest tests_py -m physics
```

`engine-python` ジョブは builder / API など非物理・非性能テストを `-m "not physics and not perf"` で実行します。

### 物理テストで明示検証する不変条件

golden 一致だけでは誤った結果を固定しうるため、テストごとに次の指標を選択して検証する。全ケースが全指標を検証するわけではない（許容値の根拠は `tests_py/physics/tolerances.py`）。

- **エネルギー収支残差**: `thermal_heat_rate_*` から節点残差を再構成
- **体積流量収支と輸送流束**: `vent_flow_rate` / `humidity_flux` / `concentration_flux`。湿気・濃度の蓄積、生成、除去を含む完全な収支検証とは区別する
- **非負であるべき量**: 絶対湿度・濃度・日射ゲインなど
- **反復回数と収束判定**: `solver.log` の `収束` / `maxBalance` / `総連成反復回数`
- **NaN・Inf の不在**: 全成果物系列 + ログ文言

### 既存テストの範囲を読む際の注意

- `test_rc_uvalue_numeric_regression` で、容量なしの壁の室温を従来の基準値と比較する。
- `test_concentration_mass_balance_nonnegative` は有限性・非負性と、枝流束から作る全節点収支の総和を検査する。各枝を両端で相殺した総和は構成上0になり得るため、蓄積・発生・沈着まで含む独立の物質収支検証にはならない。
- 濃度は、結合した未知節点の有限体積式を、区間内で係数一定とした連立系の[指数積分](math/07_time_integration.md#2-行列指数濃度)で進める。閉鎖多室のΣV cを保存し、HRV内部のゼロ容量節点も同時に解く。
  `engine/tests_py/physics/test_transport_conservation.py`で総量保存、HRV伝達、除去、刻み細分化を独立に検査する。
- 熱流出力は枝種別で符号と意味が異なる。とくに移流の温度差由来の出力を伝導と同じ反対称流束として加算しない。

## 年間計算の比較

標準住宅の年間計算を、版の間または解法の間で比べ、完走、室の熱・水分・換気の収支、コイルの収支、能力、飽和を独立に検査しています。新旧の一致と収支の成立は、実測に対する精度を保証しません。

| 対象 | 条件 | 結果 |
|---|---|---|
| v2.8.1 | 標準住宅の蓄湿・室内建具、湿度優先の収束、再熱時の風量選択 | [検証条件と移行](releases/v2.8.1.md)・[独立解と表面収支](records/simheat_buffer_doors.md) |
| v2.8.2 | 人体発熱・空調試算の状態管理と入力検査 | [年間32条件・湿度優先8条件の比較](releases/v2.8.2.md) |
| v2.8.0 | 人体発熱の固定・当該時刻比較と、送風試算の変更前後の比較 | [年間32条件と夏季8条件](releases/v2.8.0.md)・[SimHeatとの室別熱収支比較](records/simheat_280.md) |
| v2.7.2 | ソルバー整理後の東京年間32条件をv2.7.1と直接比較 | [検証結果と旧設定の移行](releases/v2.7.2.md) |
| v2.7.1 | 東京300条件の同一入力比較と逆負荷時の停止再求解。公開32条件は実行順を反転して再確認 | [検証記録](records/tokyo300_956.md)・[変更点](releases/v2.7.1.md) |
| v2.7.0 | 東京・等級4〜7の自然室温、標準RAC、理想室負荷。南窓の日影を光線積分で照合 | [SimHeat年間ベンチマーク](records/simheat_951.md)・[変更と注意点](releases/v2.7.0.md) |
| v2.6.0 | 東京年間32条件（通常16・物理コイル16）。複数台同時上限・結露・発停境界の検証と最終整理前後の照合 | [v2.6.0 の検証](releases/v2.6.0.md#検証)・[MCPの比較表](records/hvac_mcp_fleet_2026-12-26.md) |
| v2.5.0 | 東京2025年、標準固定96条件、通年AUTO16条件、KLU撤去116条件と湿り58条件の各段階の比較・独立監査。v2.4.0タグとの直接16代表条件比較 | [v2.5.0 のリリース記録](releases/v2.5.0.md#検証記録各改修の同一入力比較) |
| v2.4.0 と v2.3.0 | 東京2025年、全館・個別、等級4〜7、隙間0〜8倍、顕熱・湿り空気、湿度依存密度8条件を含む計104条件 | [v2.4.0 のリリース記録](releases/v2.4.0.md#最終候補の年間104条件2026-12-25確認)、[条件別CSV](records/tokyo_v2.4.0_comparison.csv) |
| v2.3.0 と v2.2.1 | 東京2025年、顕熱方式48条件 | [記録](records/tokyo_v2.3.0.md) |

通年 AUTO（暖房・冷房の設定温度を分ける運転）は、東京の標準住宅の個別・全館各1条件でだけ確認しています（[#748](https://github.com/iguchi-lab/vtsimnx/issues/748)）。

## BF・Ao/Afの熱水分交換（2026-11-15）

基準BF=0.1の風量補正、BF固定、Ao/AfのNTU近似を含む5方式を、全館空調1台の既存比較住宅で年間6条件ずつ検証した。
[検証記録](records/validation/coil_transfer_2026-11-15.json)に、ソース・実行ファイル・入力のハッシュと30条件の結果を保存している。
全条件で8,760時間、計262,800時間の受理状態、熱・水分残差、換気流量収支、AC本体と出口のRH100%以下、機器能力上限を確認した。
BF・Ao/Afは回路網の実風量からコイル状態を再構成し、表面温度下限と湿り面の湿度下限を検査した。C++ 29件、engine Python 561件も通過した。

これは温度優先・冷房27℃の年間比較で、標準住宅AC4台の `sim検討2 / 隙間比較_003` とは別の入力である。
`ideal_rh60` は飽和凝縮だけを行い、RH60%は未達評価値として扱う。湿度優先・温湿度満足の年間網羅検証を意味しない。
機器のCOP計算は独立した既存モデルを維持し、除湿側のコイル温度は渡していない。

出力から再計算する潜熱収支の許容差は、既存の吹出湿度許容差 `1e-7 kg/kg` を時刻ごとの実風量でWへ換算し、float32出力の量子化誤差を加えた値とする。
当初の一律0.03 Wの後処理判定はこの既存許容差を考慮していなかったため、判定式を修正した。ソルバ、入力、ソルバの収束許容値は変更していない。
収束と室内の設定温湿度達成は区別し、実機への適合性にはBF・伝達係数・面積の校正が必要である。

## 性能履歴（CI: `perf-history`）

DirectT キャッシュ等の改善を継続監視するため、代表ケースで次を記録します。

- builder 時間 / solver 時間（wall + `timings.simulation_total`）
- 最大メモリ（子プロセス `ru_maxrss`）
- LU 再構築回数（`DirectT cache stats` の `luFactorize` / `topoRebuild`）
- 空調再計算回数（ログ `再計算を実行します`）
- artifact サイズ

LU 再構築回数と空調再計算回数が baseline より大幅に増えた場合は不合格にします。壁時計・メモリ・artifact サイズは計算機の混雑で変わるため、大幅な退行でも WARNING だけとします。履歴 JSON は artifact に保存します。

```bash
cd engine
python tests_py/perf/run_bench.py --output /tmp/perf_report.json
python -m pytest tests_py -m perf
```

baseline 更新: `tests_py/perf/baselines/representative.json` を意図的な性能変化後に再生成してコミットします。

## 現在の回帰検証対象

- 入力/出力の取り回し（JSON正規化、artifact 取得、主要系列の読み出し）
- 補助計算 API の既存条件における再現性。出典・適用域や外部依存データまで含む一致を一律保証するものではない
- 過去ケースに対する回帰チェックの実行基盤（テストスイート）
- 空調制御の外側ループ回帰（ON/OFF・能力補正・DUCT_CENTRALの処理熱量連動風量補正による再計算要求）
- 湿気計算は Phase1（線形RC）を正式サポート対象とし、移流 + 生成 + `moisture_conductance` + `moisture_capacity` の範囲で回帰保証
- 上記小規模基準ケースの各assertionを公開 CI で実行する構成（個々の実行成功は対象commitのCI結果で確認）
- 代表ケースの性能メトリクスを公開 CI で継続記録

## 現在の未保証・注意点

- あらゆる建物条件での物理妥当性を包括的に保証するものではありません。
- 実測比較の網羅性は現時点で限定的です。
- 空調制御・湿気連成などはケース依存性が高く、利用前の個別検証が必要です。
- 湿気の非線形HAM（吸着等温線ヒステリシス、物性の温湿度依存、液水移動など）は将来拡張対象です。
- 性能の厳密 SLA（絶対 ms 上限）は未設定です。

- 過去の指摘は[レビュー記録](archive/documentation_review_2026-09.md)、v1.8.1で修正した範囲は[修正記録](releases/v1.8.1.md)を参照する。低代謝域のPMV発汗項とガラス日射の未吸収分はv1.8.1の修正対象外だった。発汗項はその後、[v2.7.0](releases/v2.7.0.md)で修正した。

## 判定指標（運用目安）

公開版での判定は、次の観点を段階的に整備します。

- **収支残差**: energy balance / mass balance residual（節点流量和など成果物から検証可能な代理指標を含む）
- **比較誤差**: 既存手法との差（時系列・統計指標）
- **再現性**: 同条件再計算での一致性
- **収束**: ログ上の収束フラグと反復回数
- **性能**: baseline 比の大幅退行（回数は不合格、時間は警告）

しきい値はケース種別ごとに定義し、検証ケース追加時に更新します（`tests_py/physics/tolerances.py`）。

## ドキュメントとの対応

- 文書の層: `README.md`
- 入力の意味: `ai_input_guide.md`
- 実行の最短コード: `builder_input_quickstart.md`
- ノード/ブランチ早見表: `node_branch_schema.md`
- engine 実装契約: `../engine/docs/README.md`
- C++テストの具体例: `../engine/docs/cpp_test_catalog.md`
- Python 物理スイート: `../engine/tests_py/README.md`
- リリース方針: `release_policy.md`

## 仕様変更時の検証先

[仕様・実装・テスト対応表](../engine/docs/specification_traceability.md) から、主要仕様に対応する実装とテストを参照できます。
既存テストの存在、実行した結果、未検証の条件を分けて記録してください。特に、制御関数の分岐テストが通ることだけでは、連成シミュレーション全体の物理妥当性を保証しません。
数値の閾値やフォールバックを変更するときは、期待する分岐に加え、定常値・過渡応答・収支への影響を確認します。
