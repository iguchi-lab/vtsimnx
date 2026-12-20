# 次回リリースの変更点

## 湿度変化量から潜熱を求める実験機能の廃止（#461）

換気による湿度変化まで相変化として扱うおそれがあるため、`simulation.coupling.latent_coupling_mode` の `from_humidity_change`、`FromHumidityChange`、`feedback_to_thermal`、`FeedbackToThermal`、整数 `1` は入力エラーになります。自動変換は行いません。

| 目的 | 設定 |
|---|---|
| 潜熱の熱源への反映を無効にする | 省略または `disabled`（0） |
| 材料の相変化熱を扱う | `from_phase_change`（2） |
| 換気による水蒸気の移流を含めて熱を計算する | `disabled` と `moist_enthalpy_enabled=true` を併用し、温度・湿度計算と湿気連成を有効にする |

材料の相変化熱と湿り空気エンタルピー方式は引き続き併用できません。旧方式の計算を再現する場合は旧版を使用してください。

## 壁体の応答係数法の廃止（#461）

`surface_layer_method` と各面の `layer_method` は省略するか `"rc"` を指定してください。旧指定 `"response"`、`response_method`、`response_terms`、係数の直接入力 `response` と `resp_a_*`・`resp_b_*`・`resp_c_*`、熱枝 `response_conduction` は入力エラーになります。

材料の厚さ、熱伝導率、容積比熱から `layers` を作り直してください。U値による定常計算は引き続き使用できます。RC法では熱容量を層の両端に配分するため、旧方式と過渡応答が異なる場合があります。係数の自動変換はありません。旧計算の再現には旧版を使用してください。

## 熱・風量制御の切替の廃止（#461）

必要顕熱に基づくファン速度補正、起動時の風量候補補正、単独暖房の能力超過時の熱応答推定は、従来の適用条件で標準動作を維持します。環境変数 `VTSIMNX_HEAT_SPEED`、`VTSIMNX_STARTUP_FLOOR`、`VTSIMNX_HEATING_CAPACITY_RESPONSE` は読み込まず、計算条件の記録からも外しました。旧版で無効化していた場合、同じ条件の再現には旧版と当時の設定が必要です。従来から未設定の場合は設定変更不要です。

## RH95湿度補正の切替の廃止（#461）

`VTSIMNX_RH95_FIRST` と `VTSIMNX_RH95_AFTER_FAN` による解除を廃止しました。温度優先冷房で除湿している場合の初回補正と、ファン更新後に風量が変化した場合の補正は、従来の適用条件で動作します。湿度能力・飽和・空調能力の制約は維持します。補正を無効にした過去の計算の再現には旧版を使用してください。
