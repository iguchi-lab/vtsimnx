# 検証・点検の記録

この階層は、ある時点の変更・検証・文書点検の**記録**です。現行の使い方や仕様ではありません。
記録の内容が現行の文書と食い違う場合は、[文書案内](../README.md)から辿れる現行の文書とコードを優先します。

各記録は対象の commit とソルバ・入力のハッシュを持ちます。数値やハッシュは [`validation/`](validation/) の JSON に保存しています。

## 変更・検証の記録

| 日付 | 記録 | 内容 |
|---|---|---|
| 2026-12-14 | [空調の処理熱量を移流と同じ質量流量で数える](aircon_mass_flow_2026-12-14.md) | `"mass"` で処理熱量・潜熱・能力・電力を ṁ で推定、`"volume"` のビット一致、全館空調の住宅での年間比較（#155） |
| 2026-12-14 | [換気の質量流量収支：実住宅入力での年間比較と既定の判断](vent_mass_balance_house_2026-12-14.md) | 全館空調の住宅で `"mass"`/`"volume"` を年間比較、開口密度の既定 `"upwind"` の根拠、既定切替の見送り、ε_v=1e-12 の不合格の原因（#155 第4段） |
| 2026-12-14 | [換気の質量流量収支を既定にする](vent_mass_balance_default_2026-12-14.md) | `ventilation_balance` の既定を mass に変更、`"volume"` は互換（#155 最終段） |
| 2026-12-14 | [換気の質量流量収支をオプトインで入れる](vent_mass_balance_opt_in_2026-12-14.md) | `simulation.ventilation_balance="mass"` の実装、既定経路のビット一致、単体試験、年間比較（#155 第3段） |
| 2026-12-14 | [ソルバ入力の時系列を float64 バイナリで渡す](solver_input_binary_series_2026-12-14.md) | opt-in の入力形式、全 JSON 入力との成果物一致と入力コストの計測（#203 第1段） |
| 2026-12-14 | [移流の質量流量を ρ(T_風上)·Q にした場合の影響](vent_advection_density_2026-12-14.md) | 換気のみ・標準住宅の年間計算での移流熱・空調負荷・湿気の変化（#155 第2段） |
| 2026-12-14 | [換気の質量流量化のオプトイン設計案](vent_mass_flow_design_2026-12-14.md) | 圧力の残差・受理と移流を同時に切り替える入力と定義（#155 第2段、第3段で実装） |
| 2026-12-14 | [換気の体積流量収支と質量流量収支の差](vent_mass_balance_2026-12-14.md) | 受理解での質量不釣合い、質量収支で解いた場合の外気流入の変化（#155） |
| 2026-12-14 | [畳数別ルームエアコンの校正入力と部分負荷COP](room_ac_catalog_cop_2026-12-14.md) | カタログCOPとRAC・CRIEPIの比較、推定と検証済み再現の区別（#147） |
| 2026-11-16 | [Ao/Af法の報告書式への復元](aoaf_report_restoration_2026-11-16.md) | 現在時刻の連成と乾湿境界補正の範囲 |
| 2026-11-15 | [圧力計算の行列化](pressure_sparse_blocks_2026-11-15.md) | 標準住宅・AC4台の基本ケースと Issue #33 の派生入力 |
| 2026-11-15 | [風量式の種別判定の共通化](flow_dispatch_2026-11-15.md) | 一時的な固定流量化と時刻ごとの有効状態 |
| 2026-11-15 | [湿度要求による発停・風量選定](humidity_airflow_control_2026-11-15.md) | 実回路網での候補比較、乾きコイルへの移行 |
| 2026-11-15 | [隙間比較の元入力と連成反復](gap_house_replay_2026-11-15.md) | 圧力だけが残る連成反復の修正 |
| 2026-11-15 | [複数台湿度制御の能力制限と収束](humidity_capacity_coupling_2026-11-15.md) | 回帰試験、年間・季節の各24条件 |
| 2026-11-14 | [Issue #24・#33〜#35 の改良](issue_improvements_2026-11-14.md) | 未実装として残した項目を含む |

コイル伝熱の30条件の結果（2026-11-15）は JSON のみです: [`validation/coil_transfer_2026-11-15.json`](validation/coil_transfer_2026-11-15.json)。

## 文書点検の記録（2026年9月）

当時の点検メモは [`docs/archive/`](../archive/README.md) へ移しました。

[初回](../archive/documentation_review_2026-09.md) / [v1.7.4](../archive/documentation_review_2026-09_v174.md) / [v1.7.5](../archive/documentation_review_2026-09_v175.md) / [v1.8.0](../archive/documentation_review_2026-09_v180.md) / [空調章](../archive/documentation_review_2026-09_aircon_refinement.md)

## 記録を足すとき

- ファイル名は `<主題>_<YYYY-MM-DD>.md`、数値は `validation/<同じ名前>.json` に置きます。
- 上の表に1行足します。`docs/README.md` には足しません。
- 現行の使い方や仕様が変わった場合は、記録とは別に該当するガイド・仕様を直します。
