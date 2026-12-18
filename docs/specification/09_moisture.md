# 第九章 湿気計算

対象 commit・版・確認日は[第一章](01_general.md)に同じ。文書版：本文初稿 0.4（第一章の注記を参照）。\
[全体目次](README.md)

## 1. 適用範囲

換気移流、発湿、線形湿気伝達及び容量を連立して絶対湿度 x を求める。材料ノードも x を主状態とし、求解後の current_w は current_x と同値にする。非線形吸着等温線、液水移動、結露水貯留の一般モデルではない。

## 2. 入力・記号

| 記号・項目 | 意味・単位 |
|---|---|
| x | 乾き空気基準の湿度比 kg/kg(DA) |
| V | 空気体積 m³ |
| ρ₀ | 固定の乾き空気密度 kg/m³ |
| Mⱼᵢ = ρ₀ abs(qⱼᵢ) | 実流向 j→i の空気質量流量 kg/s |
| g_i | humidity_generation の集計 kg/s |
| K_ij | moisture_conductance、kg/s |
| C_i | 正の moisture_capacity、なければρ₀V |
| Δt | 時間刻み s |

moisture_conductance は表記方向によらず双方向結合である。

### 2.1 材料の湿気容量の展開

add_moisture_capacity（既定 true）の場合、ビルダーは moisture_capacity を持つノード key ごとに、材料ノード `key_mx`（type=capacity、subtype=moisture、calc_x=true、calc_t=false、ref_node=key、初期 x は key の x、既定0）と、湿気伝達枝 `key_mx->key`（conductance=0、moisture_conductance=C_m/Δt）を加え、元ノードの moisture_capacity を除いて calc_x=true とする。C_m は内部単位 kg/(kg/kg) の容量で、moisture_capacity_unit が "J/(kg/kg')"（既定）なら moisture_capacity/2.5×10⁶、"kg/(kg/kg)" ならそのままとする。moisture_capacity は有限かつ正でなければ入力エラーとする。add_moisture_capacity=false の場合は moisture_capacity と moisture_capacity_unit を除き、材料ノードを作らず calc_x も変えない。

発湿源は指定された枝の target に加える。湿気移流の密度は固定定数で、温湿度依存密度へ自動置換しない。

## 3. 支配式と離散式

一般式は式 (9-1) とする。

![式 (9-1)](equations/eq-9-1.svg)

[数式ソース](equations/eq-9-1.tex)

C_i>0 のとき、ソルバが組み立てる行は式 (9-2) である。

![式 (9-2)](equations/eq-9-2.svg)

[数式ソース](equations/eq-9-2.tex)

固定湿度の項は現在の反復境界値で右辺へ移す。未知湿度は同時に解く。同一上流からの並列枝は合算する。x_i^n は時間段階の開始値であり、直前反復値ではない。

## 4. 容量が正でない場合

流れ・湿気リンク・発生が全てない場合は単位行 x_i=current_x_i を使う。それ以外は式 (9-1) の時間蓄積を除いた代数収支を解く。発生だけがある無容量孤立点は適切な解を持たず、求解失敗になり得る。濃度の V≤0 時の混合処理とは異なる。

## 5. 数値解法及び合格条件

現行実装は Eigen::SparseLU による疎行列直接法である。既存資料の Gauss–Seidel という記載は本対象 commit の求解方法に適用しない。構造が同じなら解析結果を、係数も同じなら分解を、右辺も同じなら解を再利用する。

r=A_x x−b とし、b のユークリッドノルムが正なら ||r||₂/||b||₂、ゼロなら ||r||₂ を許容値と比較する。tolerance が正でない場合、この関数の代替値は1e-9。非有限の解又は x<−1e-12 は不合格、−1e-12≤x<0 は0へ丸める。未収束の解はグラフへ反映しない。

## 6. 設備境界・潜熱・制約

除湿中の空調ノードは吹出重量絶対湿度の固定境界とする。停止・暖房・除湿量ゼロの空調は代数混合点として湿気回路網で同時に解く。空調に接する枝も実流量に従う湿気移流へ含め、異室間の混合と水分保存を保つ。凝縮量は吹出境界に織り込まれており、同じ除去量を残差へ重ねて加えない。

湿気伝達の moisture_transfer_type（未指定は phase_change）の phase_change、vapor_diffusion、liquid_transport、sorption は現時点で同じ KΔx の式を使う。phase_change のみ材料相変化の潜熱診断に用いる。sorption という分類値があることは非線形吸着式の実装を意味しない。

潜熱の熱への反映は simulation.coupling.latent_coupling_mode による。

| 値 | 熱源 |
|---|---|
| disabled（0、既定） | 反映しない |
| from_phase_change（2） | moisture_capacity>0 の材料ノードにだけ Q=−L_v ṁ_phase。空気ノード・換気・発湿・空調は熱源にしない |
| from_humidity_change（1、非推奨・警告） | Q=−ρV L Δx/Δt。換気による湿度変化も相変化とみなし得る |

ṁ_phase は材料から空気への向き（蒸発）を正とし、材料ノードでは phase_change 枝の正味流入量の符号を反転した値である。latent_coupling_mode を使う場合は moisture_enabled=true とし、湿度計算が有効なら calc_flag.t=true も必要とする。moist_enthalpy_enabled（第八章 §4）は calc_flag.x・calc_flag.t・moisture_enabled が全て真であることを要し、from_humidity_change（二重計上）及び from_phase_change（空気側の対向項がない）とは併用できない。いずれも違反は入力エラーとする。

線形湿気ソルバには、全ノードの x を飽和湿度へ一律にクリップする処理はない。空調潜熱処理の飽和判定と、一般の結露水モデルを区別する。

## 7. 出力・収支

humidity_x は kg/kg(DA)、humidity_flux は kg/s。収支残差は式 (9-3) とする。

![式 (9-3)](equations/eq-9-3.svg)

[数式ソース](equations/eq-9-3.tex)

空調除湿診断は吹出境界に織込み済みであり、残差へ再加算しない。

求解後、ノードごとに次の内訳 [kg/s] を評価する。数値解には影響しない診断である。

| 項目 | 内容 |
|---|---|
| storage | C(x^{n+1}−x^n)/Δt |
| ventilationTransport | 換気による正味の水蒸気流入 |
| vaporGeneration | humidity_generation |
| materialTransport | 全ての湿気伝達枝（全 moisture_transfer_type）による正味流入。残差の検算に用いる |
| materialPhaseChange | phase_change 枝だけの正味流入。from_phase_change に用いる |
| airconCondensation | 空調の除湿量。残差には含めない |
| residual | storage−(ventilationTransport+vaporGeneration+materialTransport) |

## 8. 検証・根拠

体積100 m³、ρ₀=1.2、流入・流出0.1 m³/s、外気x=0.005、初期x=0.01、Δt=60、発湿なしの場合、後退差分解は (0.01+0.06×0.005)/1.06=0.00971698113207547。

根拠：[humidity_coupling.cpp](../../engine/solver/core/humidity/humidity_coupling.cpp)、[humidity_solver.cpp](../../engine/solver/core/humidity/humidity_solver.cpp)、[humidity_network.cpp](../../engine/solver/network/humidity_network.cpp)。
SPEC-09-001：SparseLU。SPEC-09-002：負値・非有限判定。SPEC-09-003：無容量分岐。
2026-09-17：現行の行列・解法・制約を初稿化。検証実行の範囲は第十四章。
2026-12-12：材料湿気容量の展開（§2.1）、潜熱連成モードと併用条件、収支内訳を実装から記載（`moisture_capacity.py`、`sim_constants_parser.cpp`）。raw から連成設定を渡せないとした記述は誤りのため削除（第五章のとおり引き継がれる）。

### 過飽和状態の診断（#334）

湿気計算を行う場合、受理したタイムステップの空気節点（通常・空調・熱交換器。材料節点を除く）で RH が100%を超えた状態を診断する。結果 JSON の `supersaturation` は節点名ごとに、過飽和のステップ数・最初と最後の1始まりのステップ番号・最大RH[%]・湿度計算対象かどうかを記録する。助走を含み、入力外気などの固定湿度節点も含めるため、外部入力の過飽和と計算で生じた過飽和を区別できる。該当しない場合はキーを出力しない。診断は水分を除去したり潜熱を生成したりしない。

### 室内凝縮と表面結露

温度と湿度を計算し、顕熱と相変化熱を分ける場合は両方を標準で計算する。湿り空気エンタルピー方式または湿度変化全体の潜熱換算を使う場合は標準の対象外とする。`VTSIMNX_BETA_ROOM_CONDENSATION=0` で両方を解除する。`1` は解法の自動選択を抑止し、湿り空気エンタルピー方式でも凝縮を計算する。湿度変化全体の潜熱換算と明示の `1` の併用はエラーとする。

**対象と収支**

温度 $T$ は ℃、絶対湿度 $x$ と飽和絶対湿度 $x_s(T)$ は kg/kg(DA)、排水速度 $r$ は kg/s とする。

- 室内凝縮は気積が正で温湿度を解く `normal` 節点を対象とする。$r ≥ 0$、$x ≤ x_s(T)$、$r(x_s(T)-x)=0$ を満たすように室の水分源から $r$ を差し引く。
- 表面結露は、気積が正で湿度を解く `normal` 節点と湿度を解かない `layer` 節点の有効な対流枝に適用する。同じ節点対に有効な湿気伝達枝がある場合は除外する。表面温度 $T_s>0$ のとき、Lewis 数を1とし、対流熱コンダクタンス $UA_c>0$ から $G=UA_c/1006$ kg(DA)/s を求める。各面の $r=G\max(0,x-x_s(T_s))$ を室の水分源から差し引く。0℃以下の面では液水の排出を0とし、着霜の可能性を診断する。
- 凝縮位置の温度を $T_c$ とし、$r(2500800-2366.8T_c)$ W を室内凝縮なら空気、表面結露なら表面へ加える。湿り空気エンタルピー方式で明示的に計算する場合は、空気から $r(2500800+1846T_c)$ W も差し引く。液水は直ちに排出し、保持・再蒸発、着霜・融解、壁体内結露は扱わない。

**反復と合否**

室と各面の排水を連立補正し、時刻初期値から熱・水分・空調を再計算する。既存の収支検査に加え、次をすべて満たすことを要求する。

1. 室内空気は計算状態と float32 保存状態の双方で飽和以下とする。室内凝縮中は float32 の機械イプシロンを $ε$ として、数値目標 $(1-8ε)x_s(T)$ からの絶対偏差を $2εx$ 以下とする。
2. 表面の排水速度と伝達式の差は通常 $10^{-12}$ kg/s 以下とする。32回の補正後の最終判定だけ、排水速度と要求値がともに正の面では $G×10^{-8}$ を下限 $10^{-12}$、上限 $10^{-10}$ kg/s に制限した値を使う。
3. 凝縮潜熱と水蒸気エンタルピーの更新差はそれぞれ $10^{-6}$ W 未満とする。補正32回または外側反復上限で未収束なら停止する。

[実装の説明と出力項目](../../engine/docs/hvac_constraints.md)
