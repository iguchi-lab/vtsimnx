# 第十二章 電力及び消費電力量の算定

対象 commit・版・確認日は[第一章](01_general.md)に同じ。文書版：本文初稿 0.4（第一章の注記を参照）。\
[全体目次](README.md)

## 1. 適用範囲及び単位

空調機の運転点から電力・COP を評価する。入力 InputData.Q、Q_S、Q_L はW、T_in・T_exは°C、X_in・X_exはkg/kg(DA)、V_inner・V_outer・V_ventはm³/s。機器仕様の Q・P・P_fan はkWを用い、各モデル内で必要に応じてWへ変換する。COPResult.power はkW、aircon_power はW。

換気ファンの圧力・流量計算だけから電力を自動算定するものではない。HRV の回収熱は消費電力ではない。

## 2. ソルバからの呼出し

各空調の電力 P [W] と COP は、受理された運転点から表 12-1 の順で決める。

表 12-1 電力・COP の算定経路

| 条件 | P [W] | COP |
|---|---|---|
| control_mode=ideal_room_load | 0（機器電力は対象外） | 0 |
| model=IDEAL | 運転中は Q_reheat/reheat_cop、停止中は0 | 0 |
| 停止中（DUCT_CENTRAL 以外） | 0（評価しない） | 0 |
| 停止中又は処理全熱 Q≤0 | DUCT_CENTRAL で運転中又は vol_zero>0 のとき送風機電力（式 12-5、停止中は送風用の仕様、§5）、それ以外0。運転中は Q_reheat/reheat_cop を加える | 0 |
| 運転中で Q>0 | 1000·P_model+Q_reheat/reheat_cop | 再熱なしは P_model のモデル COP、再熱ありは Q/P |

P_model [kW] と COP は、機器モデルに運転点（InputData）を渡して求める。運転点の V_inner は回路網の吸込風量とする。V_outer は `ac_spec.V_outer.<cooling|heating>.rtd`（機種値）があればそれを使い、無ければ従来どおり 25.5/60 m³/s とする。V_vent=0。係数同定に使う室外機風量と、回路網の室内機実風量は区別する。X_in 又は X_ex が正でない場合は JIS 条件で補完し、警告を記録する。

運転中で Q>0 の運転点は、モデルに渡す前に適用温度範囲（表 12-2）を検査する。範囲外なら COP を外挿せず、AirconPowerFailed（aircon_power_failed）として計算を停止する。エラーには、室内側（吸込）温度・外気温度と、それぞれの適用範囲を示す。熱の計算は成り立っていても止める。寒冷地や能力不足の機器で室温が下がる入力では起こり得るので、機器の能力・外気条件を見直す。

表 12-2 電力モデルの適用温度範囲（両端を含む）

| model | 室内側（吸込）温度 [°C] | 外気温度 [°C] |
|---|---|---|
| CRIEPI・RAC・LATENT_EVALUATE | 10〜35 | −20〜50 |
| DUCT_CENTRAL | 15〜35 | −20〜50 |

範囲内でも、モデルの結果が valid=false、P_model が非有限又は正でない、又は COP が非有限又は負の場合は、同じく AirconPowerFailed として計算を停止する。推定失敗を 0 W の成功結果に置き換えない。したがって出力の 0 は、停止・零負荷・ideal_room_load のいずれかである。

## 3. RAC

冷房・暖房の電力は、負荷・外気条件から求める四次多項式 f の比に定格電力を乗じる。

![式 (12-1)](equations/eq-12-1.svg)

[数式ソース](equations/eq-12-1.tex)

暖房の z は[0,1]に制限、冷房は下限0だけを制限する。p は機器容量と dualcompressor に応じた係数表・補間で決める。

![式 (12-2)](equations/eq-12-2.svg)

[数式ソース](equations/eq-12-2.tex)

T_ref は冷房35°C、暖房7°C。z₂=q_rtd/q_max。z₁は補正処理負荷 [MJ/h] を q_max,W×0.0036 で除した値。冷房の補正処理負荷は顕熱・潜熱の処理負荷を C_HM_C C_AF_C で除す。暖房はデフロスト等を含む補正比で除す。

出力 COP の分子は、冷房では入力負荷 L_CS+L_CL、暖房では入力 L_H のkW値である。モデル内部で制限した処理負荷と必ず一致すると仮定しない。係数表の全数値及び負荷補正の細目は独立節として追加詳細化する。

## 4. CRIEPI

機器仕様から同定した R(Q)=aQ²+bQ+c と補機相当の P_c を使う。ここで Q、P_c はkW。冷房で蒸発温度 T_e を飽和回避処理後の値とし、M_c を凝縮側空気質量流量、c_p,ex を比熱とする。

![補助式](equations/eq-12-aux-3.svg)

[数式ソース](equations/eq-12-aux-3.tex)

![式 (12-3)](equations/eq-12-3.svg)

[数式ソース](equations/eq-12-3.tex)

冷凍サイクルの温度差 ΔT=T_cnd−T_evp には下限 ΔT_min=5 K を設ける（モデル仕様）。外気が室内より低い冷房や、外気が室内より高い暖房では閉形式の ΔT が小さい又は負になり、COP が発散又は負になるためである。冷房では、分母・分子が有限、|分母|>1e-12、結果が有限かつ正で、かつ閉形式解の ΔT=D+C/COP が ΔT_min 以上なら閉形式解を使う。それ以外は ΔT=ΔT_min として理論 COP を A/ΔT_min に固定し、COP=R_cop·Q/(Q+P_c·R_cop) を直接求める（反復なし）。この場合 COP は有限かつ正で、外気がさらに下がっても増えない。JIS の min/rtd/max 点では ΔT が下限を上回るため、仕様 COP の ±1% 以内の再現は変わらない。

暖房は閉形式候補を評価して、ΔT が ΔT_min 以上かつ飽和回避が不要なら採用し、そうでなければ反復へ戻す。反復でも ΔT=max(T_cnd−T_evp, ΔT_min) とする。係数同定、暖房の閉形式及び飽和回避の全条件は追加詳細化対象。電力は input.Q/1000/COP [kW] とする。

## 5. DUCT_CENTRAL

定格点の熱源効率と理論効率の比 e_r,rtd を[0,1]に制限し、e_r,min=0.65e_r,rtd、e_r,mid=0.95e_r,rtd とする。負荷が最低能力以下では原点から比例、中間点・定格点までは区分線形補間する。定格超過で e_r,rtd>0.4 の場合は低下させ、下限0.4を適用する。それ以外の定格超過は定格比を用いる。

![式 (12-4)](equations/eq-12-4.svg)

[数式ソース](equations/eq-12-4.tex)

送風機は、内部風量 v をm³/hに変換して式 (12-5) により求める。

![式 (12-5)](equations/eq-12-5.svg)

[数式ソース](equations/eq-12-5.tex)

給気量・設計風量・定格ファン電力のいずれかが非正、又は分母の絶対値≤1e-9なら0。F_SFP はモデルの定数。理論効率は熱交換器・冷媒計算の結果を使う。ファンは既に総電力に含まれるので別加算しない。

## 6. LATENT_EVALUATE

熱交換器面積を定格能力5600 Wを境に選び、表面温度から冷媒の理論効率を評価する。冷房の q=Q_W/1000 に対する効率比は −0.0316q²+0.2944q。ファン電力は正の能力に対して式 (12-6) とする。

![式 (12-6)](equations/eq-12-6.svg)

[数式ソース](equations/eq-12-6.tex)

能力≤0ならファン電力0。圧縮機電力とファン電力を加え、入力処理熱量のkW値との比をCOPとする。熱交換器・冷媒補正式と暖房の詳細は追加詳細化対象。

## 7. 消費電力量の集計

ソルバの確認済み系列は電力[W]であり、本節の電力量は利用者側の後処理として定義する。各行がΔt秒区間を代表する条件で、式 (12-7) を使う。

![式 (12-7)](equations/eq-12-7.svg)

[数式ソース](equations/eq-12-7.tex)

1000 Wを1800秒ずつ2区間なら1 kWh。時刻ラベルの差だけで最後の一行を落とさない。推定失敗の0、欠測、失敗ランを有効な零消費として集計しない。平均COPは単純平均と熱量加重で意味が異なるため、期間熱量/期間電力量で求める場合はその定義を明記する。

## 8. 検証・根拠

[aircon_controller.cpp](../../engine/solver/aircon/aircon_controller.cpp)、[運転点作成](../../engine/solver/aircon/aircon_latent.cpp)、[RAC](../../engine/acmodel/rac_model.cpp)、[CRIEPI](../../engine/acmodel/criepi_model.cpp)、[DUCT](../../engine/acmodel/duct_central_model.cpp)、[LATENT](../../engine/acmodel/latent_evaluate_model.cpp)。
SPEC-12-001：kW→W。SPEC-12-002：例外捕捉後の0出力。SPEC-12-003：電力量は後処理。
既存 [acmodel テスト](../../engine/solver/tests_cpp/test_acmodel_core.cpp) の全モデル実行は今回未実施。
2026-09-17：主計算式と呼出し境界・失敗時の取扱いを初稿化。
2026-12-12：§2 を実装に合わせて修正。電力推定の失敗は要素を0のまま残すのではなく AirconPowerFailed で停止する。ideal_room_load・IDEAL・停止中の DUCT_CENTRAL 送風・再熱の扱いを表 12-1 に記載（`aircon_power.cpp`）。
2026-12-13：§2 に、運転点の適用温度範囲の検査と表 12-2 を追加（#125）。範囲外は外挿せずに止め、エラーに温度と範囲を示す。RAC も同じ範囲で検査する（従来 RAC はモデル内で範囲を検査していなかった）。
