# 第五章 計算用 JSON 及び計算初期化

対象 commit・版・確認日は[第一章](01_general.md)に同じ。文書版：本文初稿 0.4（第一章の注記を参照）。\
[全体目次](README.md)

## 1. 適用範囲

本章は C++ ソルバが読む構造を対象とする。ビルダーが生成する部分集合と、C++ が追加で受理する設定を区別する。API の raw JSON に追加設定を書くだけでは、この構造がそのまま渡されるとは限らない。

## 2. 主要項目

| パス | 内容・単位 | 初期化上の役割 |
|---|---|---|
| simulation.index | start、end、timestep [s]、length | 計算期間 |
| occupants[] | room、count 配列、total_W、sensible_W、reference_C、slope_W_K、weights | 受熱先の重みは室を含み総和 1。室温に対する係数を時刻ごとに初期化する |
| simulation.tolerance | ventilation、thermal、convergence、用途別値 | 停止及び物理収支の判定 |
| simulation.calc_flag | p、t、x、c | 物理分野の実行選択 |
| nodes | 展開済みノード | 固定状態・未知状態・機器状態 |
| ventilation_branches | 展開済み換気枝 | 接続と流量特性 |
| thermal_branches | 展開済み熱枝、湿気枝 | 伝達・容量・履歴・発生 |
| aircon、heat_recovery_vent | ビルダーが返す機器情報 | 実際の回路網接続は生成されたノード・枝で表す |

API・CLI からソルバへ渡すとき、長い時系列は既定で float64 の別ファイル `<入力名>.series.f64.bin` に分け、JSON には `{"$series": 番号}` と配列の位置を残す。同じ内容の配列は1本にまとめる。ソルバは読込み直後に配列へ戻すので、結果は全て JSON で渡した場合と一致する。`VTSIMNX_INPUT_SERIES=json` で、全て JSON の入力に戻せる。形式は[設計記録](../records/solver_input_binary_series_2026-12-14.md)にある。第三章 §6.1 の series とは別の、サーバー内部の形式である。

計算用ノードの ref_node は容量等の参照先、in_node・set_node・outside_node は機器の参照先とする。raw の thermal_mass、surfaces を C++ が同じ方法で自動展開すると仮定しない。

## 3. C++ の計算条件

start・end は文字列、timestep・length は数値として読み込む。tolerance の ventilation・thermal・convergence は数値が必要であり、欠落又は型不正は runtime_error とする。

thermal は、aircon_temperature [K]、thermal_balance [W]、thermal_linear_residual [相対値] の初期値へコピーする。個別キーがある場合は個別値で上書きする。同じ数値から始まっても、三者の次元は異なる。aircon_restart_band [K] は再起動ヒステリシス床で、thermal とは独立に扱う。0 以上の有限値が必要。未指定時の扱い（通常暖房 0.1 K と再試行、その他 0.01 K）は第十一章 §2.3 による。

## 4. 追加計算設定（v1.8.1以降はraw/APIからも引継ぎ）

| 計算用 JSON の項目 | C++ 側の取扱い | raw ビルダー |
|---|---|---|
| simulation.iteration.max_inner | 正の整数、既定100 | 引継ぎ・型検証 |
| simulation.iteration.max_coupling | 正の整数、未指定は max_inner | 引継ぎ・型検証 |
| simulation.iteration.max_aircon_control | 正の整数、未指定は max_inner | 引継ぎ・型検証 |
| simulation.max_inner_iteration | iteration 自体がない場合の旧形式 | 引継ぎ・型検証 |
| simulation.max_coupling_iteration | 読込み順で新形式の値より後に上書き | 引継ぎ・型検証 |
| simulation.max_aircon_control_iteration | 同上 | 引継ぎ・型検証 |
| simulation.coupling | 湿気・潜熱・エンタルピー等の連成設定 | 引継ぎ・範囲検証 |
| simulation.log | ログの設定 | verbosityを保持。debugは指定レベル以上へ引上げ |
| simulation.warmup | ビルダーが埋めた助走メタデータ | C++は読まない。index は助走込み |

通常のrun_calcもAPI・ビルダーの同じスキーマを経由する。反復上限は正の整数、緩和係数は0より大きく1以下、log.verbosityは0～3。未知キーはstrip/errorに従う。湿り空気エンタルピー連成と潜熱モードの組合せ制約はC++パーサでも検査する。

## 5. 未知量と境界

calc_p、calc_t、calc_x、calc_c を物理量ごとに解釈する。同一ノードで、温度は未知、湿度は固定という指定ができる。空調ノードは入力上 calc_x=false だが、湿気計算では運転状態により役割が変わる。除湿中の冷房は吹出湿度の固定境界、停止・暖房・除湿量ゼロの冷房は混合未知数とする（第九章 §6、第十一章 §3）。

calc_x=True のノードの x・w、calc_c=True のノードの c は初期値であり、2時刻目以降は前の時刻の解を引き継ぐ。全要素が同じ配列（長さ1を含む）は初期値に畳み、時刻で変わる配列は builder とパーサの両方で拒否する。配列を各時刻の値として読むと、解いた状態を毎時刻上書きするためである。calc_*=False のノードでは従来どおり時系列の境界値とする。

熱容量ノードは ref_node を用いた旧状態を熱枝へ与える。湿気容量ノードは正の moisture_capacity を持つ未知湿度として方程式へ入る。旧 response_conduction 枝は受理しない。

## 6. 出力・例外・確認

初期化の結果はノード状態、接続グラフ、計算定数であり、まだ結果系列ではない。欠落ノード・型・参照不正の拒否条件はパーサごとに異なる。raw 検証だけで計算成立を保証しない。特異な圧力・熱・湿気系は求解段階でも失敗し得る。

根拠：[simulation パーサ](../../engine/solver/parser/sim_constants_parser.cpp)、[ノードパーサ](../../engine/solver/parser/nodes_parser.cpp)、[枝パーサ](../../engine/solver/parser/branches_parser.cpp)、[builder の型](../../engine/app/builder/config_types.py)。
SPEC-05-001：用途別許容値。SPEC-05-002：反復上限の優先順。読解確認、C++ の起動確認は今回未実施。
2026-09-17：入力経路の差と初期化を初稿化。
2026-12-12（0.4）：対象 commit と照合し、他章の改訂に関係する記述を修正。
2026-12-26：§2 に、時系列を別ファイルで渡す形式（v2.6.0 からの既定）を追記。
