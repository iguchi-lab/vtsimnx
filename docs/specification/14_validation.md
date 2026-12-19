# 第十四章 検証方法及び適用限界

対象 commit・版・確認日は[第一章](01_general.md)に同じ。文書版：本文初稿 0.4（第一章の注記を参照）。\
[全体目次](README.md)

## 1. 基準

仕様本文は対象 commit の実装を基準とする。既存文書との不一致は実装どおりの本文へ修正し、[付録](appendices.md)に対応を記録する。実装が物理的に理想的でない場合も、実際の処理を改善後の想定へ書き換えない。

### v2.3.0 での確認範囲

[東京の年間比較](../records/tokyo_v2.3.0.md)では、全館と個別の標準住宅で既定の顕熱方式を検証した。完走、熱収支、飽和、機器能力、設定温度未達を別々に集計する。旧版が停止した条件では停止までの値を年間値として扱わない。新旧での一致や収支の成立だけで機器電力の実測精度を保証することはできない。

湿り空気方式は明示指定で使用する。長期停止後の高温、適用温度域外の機器電力、低負荷時の発停を調べる場合は、[設備制御](11_equipment.md)・[電力](12_power.md)の条件も確認する。

## 2. 検証の区分

| 区分 | 内容 | 言えること |
|---|---|---|
| 実装読解 | 分岐、式、型、既定値の確認 | 対象ソースとの対応 |
| 実装呼出し | 実際の Python 関数と期待値の比較 | 実行した入力条件での一致 |
| 算術例 | 記載式を独立に評価 | 転記した例の算術的一致 |
| ソルバ検証 | C++ を実行し既知解・収支・回帰と比較 | 実行対象の数値特性 |
| 全体検証 | HTTP から成果物取得まで | 統合経路の成立 |

算術例の合格を C++ の合格と表示しない。

## 3. 今回用意した再現スクリプト

[examples/verify_examples.py](examples/verify_examples.py)を使用する。依存はプロジェクトの Python 依存ライブラリであり、pytest は使用しない。リポジトリのルートで次を実行する。

~~~text
python docs/specification/examples/verify_examples.py
~~~

出力は同ディレクトリの raw_example.json、solver_example.json、verification_results.json。既存のユーザー入力を使用せず、仕様書専用の最小例を生成する。各条件に assert を設け、失敗時に合格報告を残さないよう、報告ファイルは全確認完了後に書く。

## 4. 仕様と確認方法

| 仕様 ID | 確認条件 | 方法 |
|---|---|---|
| SPEC-02-001 | Series・DataFrame・非有限値を JSON 互換にする | to_jsonable を呼出す |
| SPEC-02-002 | JST付きindexがUTC相当のnaive時刻へ変わる、不等間隔を拒否 | 正規化関数を呼出す |
| SPEC-02-PRECISION | ns精度は3600秒、us精度は4秒になる実装上の制約 | 正規化関数を呼出す |
| SPEC-03-001 | 枝配列省略を空配列として処理 | build_config を呼出す |
| SPEC-03-002 | raw coupling・iterationは生成JSONに残る | build_config を呼出す |
| SPEC-03-003 | 長さ1の展開と不一致の拒否 | 実装ユーティリティを呼出す |
| SPEC-04-002 | 空気・残余容量への分割、容量不足の拒否 | build_config を呼出す |
| SPEC-04-003 | 湿気容量の単位換算・枝係数・無効化 | build_config を呼出す |
| SPEC-09-001 | 一室の後退差分式の値 | 算術例。SparseLU の実行ではない |
| SPEC-10-001 | 一室の濃度指数更新値 | 算術例。C++の実行ではない |
| SPEC-11-002 | 排気0時の回収顕熱例 | 算術例。C++の実行ではない |
| SPEC-12-003 | W・秒からkWhへ積算 | 算術例 |
| SPEC-13-001/002 | f32の並び、空系列、サイズ不正 | decode_f32_series を呼出す |

実行結果と時刻は verification_results.json を参照する。既存 pytest は builder ディレクトリ全体、test_to_jsonable.py、test_artifacts_negative_cases.py、test_run_calc_time_index_from_config.py の計131件を実行し、全件成功した。C++ ビルド・CTest・全体の物理回帰・HTTP 通信も今回の実行対象外である。

## 5. 今後の詳細検証

換気は逆流・微小差圧・ファン接点・固定圧力・並列流路を検証する。熱は単一抵抗、単一容量、壁の定常・過渡、CTF履歴、放射係数と面積を検証する。湿気は双方向リンク・無容量・負値拒否・外側反復回数を変えた時間積分を検証する。濃度は発生・沈着・除去・無容量と多室の時間刻み依存を検証する。電力は零負荷、停止、例外、各機種の定格・部分負荷を分ける。

相対誤差・絶対誤差・収支残差の許容値は、物理量、保存精度、基準解に応じて定める。「テストファイルがある」だけでは仕様の全条件を検証済みとしない。

## 6. 初稿の範囲

14章すべてに本文を置くが、全節の詳細化完了とはしない。第二章の補助関数ごとの係数、第三～五章のエラー表（入力項目の型・範囲・単位は自動生成の[項目一覧](../../engine/docs/raw_config_fields.md)による）、第十一章の待ち時間、第十二章の機種別係数表と冷媒計算の完全展開を残作業とする。

既存実装説明へのリンクは根拠であり、この不足を本文記載済みと数えない。
2026-09-17：確認方法、対象及び未実行範囲を明示。

## 7. 0.3 改訂の確認範囲

0.3 で追記した第二・七・八・十一章の内容は、対象 commit のソース読解と、各変更に付属する検証記録との照合で確認した。本改訂の作業では C++ ビルド・CTest・pytest を再実行していない。各変更の実行による確認は、次の記録に記載された範囲に限る。

| 対象 | 記録 | 記録された確認 |
|---|---|---|
| 圧力の疎なパラメータ構成 | [pressure_sparse_blocks](../records/pressure_sparse_blocks_2026-11-15.md) | C++29件、engine Python553件、人工回路網の既知解、標準住宅AC4台の年間一致 |
| 流量式の区分 | [flow_dispatch](../records/flow_dispatch_2026-11-15.md) | 同上の回帰と区分の切替試験 |
| 圧力のみ未収束時の精密化 | [gap_house_replay](../records/gap_house_replay_2026-11-15.md) | Issue #33 元入力の1月744時間・5条件 |
| Ao/Af の復元 | [aoaf_report_restoration](../records/aoaf_report_restoration_2026-11-16.md) | 報告書の湿潤条件の参照値、24試験、168時間の住宅計算 |
| 湿度要求の風量選定 | [humidity_airflow_control](../records/humidity_airflow_control_2026-11-15.md) | 5潜熱方式の年間計算と独立の水分収支 |
| 複数台湿度制御 | [humidity_capacity_coupling](../records/humidity_capacity_coupling_2026-11-15.md) | 回帰試験、合成気象の年間、住宅の季節・年間各24条件 |
| 窓透過日射の配分、零容量層、暖房ファン探索、NaT | 各 commit の単体テスト（test_scr_distribution_simheat.py、test_surfaces_response_conduction.py、test_aircon_controller.cpp、test_to_jsonable.py） | テストの存在と内容を読解。本改訂での実行はしていない |
