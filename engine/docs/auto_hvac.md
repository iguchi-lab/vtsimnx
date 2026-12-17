# 熱換気連成の自動選択（β、⑰）

環境変数 `VTSIMNX_BETA_COUPLING` を指定したプロセスでのみ有効。未指定時は従来どおり。

|値|解法|温度優先・吸込室＝制御室のRAC|
|---|---|---|
|未指定|従来法|従来の熱量算定|
|sequential_hvac|従来法固定|⑨-5|
|newton_hvac|毎時刻の初回制御でNewtonを試行|⑨-5|
|auto_hvac|時刻ごとに選択|⑨-5|

⑨-5は熱・湿度を計算する温度優先・直接還気のRACで、乾き空気質量流量と吸込・吹出のエンタルピー差から機器の処理熱量を算定する。固定風量でも圧力計算でも同じ判定を用いる。圧力を解かない入力はNewtonの対象外で従来の逐次解法を使うが、機器能力の物理式は変えない。乾き顕熱回路網での移流熱は従来の乾き空気比熱を用い、機器全熱の値とは区別する。β未指定時の熱量算定と電力モデルの式は変更しない。後ろの3モード間では同じ熱量算定で解法を比較できる。

```sh
VTSIMNX_BETA_COUPLING=auto_hvac ./vtsimnx_solver input.json output.json
```

## 選択手順

時刻ごとの入力と運転初期状態を反映してから、最初の外側反復で使う解法を決める。⑭の実測時間の比較は廃止した。計算機の混雑で選択履歴が変わるのを防ぐためである。

1. 圧力または熱計算が無効、あるいは湿りエンタルピー連成が有効なら従来法を使う。
2. 運転中のダクト機があれば、[㉘](hvac_constraints.md#duct-newton)の試験スイッチを併用した場合を除き従来法を使う。風量を決めるために先行する逐次計算が必要で、⑰の試験ではその後のNewton試行による時間短縮が安定しなかった。全館空調でも運転開始時点で停止中なら次の判定へ進む。
3. 温度優先・吸込室＝制御室の運転中RACで、暖房時に室温が設定温度より高い、または冷房時に低い状態が空調温度許容差を超えていれば、時刻全体を従来法に任せる。スケジュール起動時にONを仮定するために生じる逆方向の熱量候補を減らす予測であり、発停や能力を確定しない。
4. その他は原則Newtonを試す。初期状態（停止・1台・複数台）ごとに試行後の不採用が2回続いた場合、その区分の次の4時刻は従来法を使う。再試行が不採用なら8、16、最大32時刻まで待つ。採用時は履歴をリセットする。履歴は計算ごとに独立し、完了時刻だけを数える。これらの値は暫定値である。
5. 候補が不適合なら同じ時刻に従来法へ戻る。風量補正、湿度・潜熱反復、収支・能力検査は維持する。外側の再計算は従来法で行う。

## 出力

`metrics.auto_hvac` の `steps` は完了時刻数、`sequential` は従来法を最初から選んだ回数。Newtonの選択・実試行・内側採用をそれぞれ `newton_selected`、`newton_attempted`、`newton_accepted` で示す。`fallback` は実試行と内側採用の差。内側採用後にも外側で再計算することがある。

`by_state` の区分は `idle`、`single`、`multiple`、`duct`、`excluded`。各区分に発生した項目だけ出力し、全項目の合計は `steps` に一致する。1時刻で複数の検査に該当し得る場合、最初に候補を棄却した理由を記録する。

|項目|意味|
|---|---|
|ineligible / duct_sequential / rac_opposite_start / cooldown|対象外・ダクト機運転・初期室温による予測・一時休止のため従来法を選択|
|duct_ineligible / duct_load|㉘の機器・回路条件外、または必要顕熱が停止域・逆方向・能力超過|
|not_attempted / accepted|Newton選択後に未試行・内側採用|
|rac_opposite_load / rac_capacity|候補の吹出温度差が運転方向と逆・エンタルピー差に基づく上限超過|
|rac_temperature_guard|数値保護の吹出温度範囲を逸脱|
|rac_invalid_state / rac_missing_limit / rac_invalid_humidity / rac_latent_or_reheat / rac_invalid_bound|RACの状態、能力、湿度、潜熱処理、限界温度の検査で不採用|
|model_build / topology / unsupported_mode / invalid_tolerance|モデルの組立・節点対応・モード・許容値の問題|
|initial_state / nonfinite_residual / newton_step / iteration_limit|初期値・非有限残差・更新失敗・反復上限|
|full_balance / full_jacobian / thermal_postprocess|全体系の収支、最終残差または可逆性、熱後処理の検査で不採用|
|timestep_retry / unknown_rejection|時刻の再試行で初回採用を取り消した場合・理由未分類|

`rac_opposite_start` は試行前の予測、`rac_opposite_load` は求解した候補の判定である。両者を合算してNewton不採用率を求めない。自動選択は最短時間を保証しない。
