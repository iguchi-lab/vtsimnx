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
