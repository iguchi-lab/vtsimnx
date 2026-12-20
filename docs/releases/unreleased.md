# 次回リリースの変更点

## 湿度変化量から潜熱を求める実験機能の廃止（#461）

換気による湿度変化まで相変化として扱うおそれがあるため、`simulation.coupling.latent_coupling_mode` の `from_humidity_change`、`FromHumidityChange`、`feedback_to_thermal`、`FeedbackToThermal`、整数 `1` は入力エラーになります。自動変換は行いません。

| 目的 | 設定 |
|---|---|
| 潜熱の熱源への反映を無効にする | 省略または `disabled`（0） |
| 材料の相変化熱を扱う | `from_phase_change`（2） |
| 換気による水蒸気の移流を含めて熱を計算する | `disabled` と `moist_enthalpy_enabled=true` を併用し、温度・湿度計算と湿気連成を有効にする |

材料の相変化熱と湿り空気エンタルピー方式は引き続き併用できません。旧方式の計算を再現する場合は旧版を使用してください。
