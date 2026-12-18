# 東京2025年の空調解法比較（#320、第3段階）

2026-12-18。基準 31a076a8af40ee22a837f23b7c33758a3d9e0dc8（2.2.1）。目的は同じ境界条件と機器式で解法差を測ること。標準住宅の実測再現や省エネ率の評価には用いない。

## 気象と計算条件

- [Meteostat 東京47662](https://meteostat.net/en/station/47662) のUTC時刻を9時間進めた2025年JST。気温・相対湿度はGHCNh 8220、ISD Lite 350、DWD MOSMIX 190時間。風速・風向のMOSMIXは192・193時間。全時刻が観測値ではない。風速をm/sに換算し16方位へ丸め、湿度は101325 Paで換算。
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) のERA5（35.75°N、139.75°E）。直達法線・水平面拡散日射は前1時間平均を配信時刻に配置。夜間放射は気温・水蒸気圧・雲量の近似（式はスクリプト参照）。時刻補正の感度は未評価。気象ファイルは転載しない。
- ⑤P例の基礎断熱・等級6、隙間倍率1。個別は第3種換気、LD・子供室1がRAC、寝室・子供室2が電中研。全館はダクト機＋全熱交換。既存の標準住宅スケジュールを使用。助走は同一年末を循環した408時間、本計算8760時間、刻み3600秒。実際の2024年12月の履歴は再現しない。
- 換気5e-7、熱・連成1e-3。厳格化は後二者を1e-5。集計は助走を除外。選択回数だけは助走込み。電力は機器出力 aircon.power の和。判定は既存の年間試験（顕熱・潜熱・電力の毎時解法差0.1 W、未達差0.001 K）を参照。過飽和や室収支も別途評価。
- audit_standard_rooms で圧力・温度・湿度を解く正の気積の全13室を検算。保存された枝熱流、風上からの移流、発湿、蓄湿（助走最終値を使用）、乾き空気質量流量を再集計。f32保存の丸めを含む。機器熱量の定義自体の正しさは室の収支だけでは決まらない。

## 解法と負荷定義

未指定→sequential_hvac では、個別の室温・湿度や枝熱流は同じでも、直接還気RACの機器負荷が[エンタルピー差基準](../../engine/docs/auto_hvac.md)に替わる。電力差はLD +6.825、子供室1 +1.607 kWh、電中研2台は不変。電力式は同一。全館でもファン探索の精密化が入るため、未指定→明示逐次で最大潜熱差0.1172 W。解法比較には同じ負荷定義のペアを使う。

全館の auto_hvac は停止判定5247回にNewtonを採用、運転判定3921回は逐次。別試験 duct は両解法とも能力制約とダクト試行のスイッチを指定。運転判定の3472回で採用、269回は試行後棄却、180回は試行を見送り。個別の通常許容値は8480回採用、192回棄却（能力41、逆方向負荷151）、496回は逐次を直接選択。

## 年間結果

通常・tight・ductは明示逐次から自動、numericは未指定から解法だけの自動、defaultは未指定から明示逐次。差は右−左、最大差は毎時の絶対値。

|条件|左 kWh|右 kWh|差 kWh|室温 K|RHポイント|顕熱 W|潜熱 W|電力 W|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|ac4|751.5391903|751.5395933|+0.00040307|0.00039673|0.0086309|0.049683|0.03302|0.012756|
|05p|2658.4017223|2658.4017275|+0.00000523|7.6294e-06|0.00025479|0.0041504|0.00036621|0.0014648|
|ac4-tight|751.5395972|751.5395939|-0.00000329|5.722e-06|0.00042926|0.00054932|0.0019684|0.00024414|
|05p-tight|2658.4014104|2658.4014100|-0.00000047|3.8147e-06|0.00028077|0.00024414|0.00036621|0.00012207|
|duct|2658.4027151|2658.4011375|-0.00157762|0.00021362|0.00062353|0.027649|0.08551|0.060974|
|ac4-numeric|743.1078144|743.1082134|+0.00039902|0.00039673|0.0086309|0.049255|0.031677|0.012604|
|05p-numeric|2658.4006805|2658.4006861|+0.00000565|7.6294e-06|0.00025556|0.0041504|0.00036621|0.0014648|
|ac4-default|743.1078144|751.5391903|+8.43137585|0|0|61.293|39.674|26.417|
|05p-default|2658.4006805|2658.4017223|+0.00104179|9.5367e-05|0.00084891|0.021606|0.11719|0.070496|

14計算完走。全13室の過飽和、機器出力の上限超過（入力定格または最大値＋1 mW）、停止中の処理熱量、未達絶対値0.1 K超はいずれもゼロ。未達は機器の出力指標で、全室の設定温度維持を意味しない。

解法のみの試行で個別の8.43 kWh差が消える。第3段階では既定の機器負荷算定・風量制御を維持し、解法選択を独立させるのが妥当。台数・断熱気密の異なる条件、短時間刻み、能力不足、他地域はこの年間試験の範囲外。部屋別の流量・温湿度の再現性を確認した範囲を超えて一律に切り替えない。

## 各室の毎時最大絶対残差

方式ごとに全設定・本計算全時刻の最大。順に熱 W、水分 kg/s、乾き空気 kg/s。

|室|個別 熱|個別 水分|個別 空気|全館 熱|全館 水分|全館 空気|
|---|---:|---:|---:|---:|---:|---:|
|和室|2.617e-05|2.247e-10|5.99e-08|2.364e-05|2.173e-10|5.95e-08|
|LD|0.0001733|6.436e-10|6.039e-08|4.708e-05|2.912e-10|5.955e-08|
|台所|8.799e-06|1.132e-10|5.963e-09|2.021e-05|9.95e-11|5.196e-08|
|浴室|2.172e-06|4.23e-11|5.966e-08|8.353e-06|3.184e-11|5.724e-08|
|1階トイレ|1.235e-06|5.301e-11|5.082e-09|1.225e-06|2.714e-11|8.731e-09|
|洗面所|4.385e-06|4.302e-11|5.992e-08|4.087e-06|4.663e-11|6.014e-08|
|ホール|7.793e-06|1.945e-10|6.015e-08|7.51e-06|1.724e-10|5.99e-08|
|クローゼット|6.616e-06|6.953e-11|5.997e-08|3.874e-06|6.776e-11|5.85e-08|
|寝室|4.071e-05|3.859e-10|5.998e-08|2.296e-05|1.765e-10|6.024e-08|
|子供室1|8.464e-05|4.814e-10|5.854e-08|2.199e-05|1.418e-10|5.3e-08|
|子供室2|8.687e-05|4.543e-10|5.837e-08|2.199e-05|1.373e-10|5.918e-08|
|2階ホール|9.162e-06|1.568e-10|5.965e-08|5.722e-06|2.324e-10|6.129e-08|
|2階トイレ|1.261e-06|5.338e-11|5.572e-08|2.276e-06|2.949e-11|2.809e-08|

## 再実行

リポジトリ直下で作業。Linux、GCC、Release（-O2 -DNDEBUG、KLUあり）、Python 3.12、pandas 2.2.3、numpy 2.3.5。既存のβ環境変数を解除し、標準の solver をビルドしてから空の作業ディレクトリを使用する。

```bash
set -eu
root=$PWD
export PYTHONPATH="$root:$root/engine"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
solver="$root/engine/build/vtsimnx_solver"
mkdir tokyo-run
cd tokyo-run
for y in 2024 2025; do
  curl -fLsS "https://data.meteostat.net/hourly/$y/47662.csv.gz" -o "$y.gz"
done
curl -fLsS 'https://archive-api.open-meteo.com/v1/archive?latitude=35.69&longitude=139.76&start_date=2025-01-01&end_date=2025-12-31&hourly=direct_normal_irradiance,diffuse_radiation,cloud_cover&models=era5&timezone=Asia%2FTokyo' -o solar25.json
for c in ac4 05p; do
  python "$root/scripts/tokyo_annual.py" "$c"
  mkdir "$c-default"
  (cd "$c-default" && "$solver" "../$c.json" out.json)
done
ln -s 05p.json duct.json
for c in ac4 05p ac4-tight 05p-tight duct; do
  for m in sequential_hvac auto_hvac; do
    mkdir "$c-$m"
    (cd "$c-$m"
     if [ "$c" = duct ]; then
       export VTSIMNX_BETA_HVAC_CONSTRAINTS=1 VTSIMNX_BETA_DUCT_NEWTON=1
     fi
     VTSIMNX_BETA_COUPLING="$m" "$solver" "../$c.json" out.json)
  done
  python "$root/scripts/compare_tokyo.py" "$c" > "$c.report"
done
for c in ac4 05p; do
  python "$root/scripts/compare_tokyo.py" "$c" default sequential_hvac > "$c-default.report"
done
```

numeric は検証専用の別ビルド。下記差分を基準版の別作業ツリーに適用し、環境変数 VTSIMNX_BETA_COUPLING は未指定のまま、VTSIMNX_TRIAL_AUTO_ONLY=1 で ac4、05p を各々「ケース名-numeric」で計算する。比較は compare_tokyo.py の引数を「ケース名 default numeric」とする。この変更は全入力に試行を要求するため一般利用には向かない。本体には追加しない。

```diff
diff --git a/engine/solver/core/dry_coupling.cpp b/engine/solver/core/dry_coupling.cpp
index c0d59f7..b11a1d6 100644
--- a/engine/solver/core/dry_coupling.cpp
+++ b/engine/solver/core/dry_coupling.cpp
@@ -1017,6 +1017,7 @@ Result predict(VentilationNetwork& vent, ThermalNetwork& thermal,
 const char* selectedMode(const VentilationNetwork& vent, const ThermalNetwork& thermal,
                          const SimulationConstants& constants) {
     if (const char* mode = std::getenv("VTSIMNX_BETA_COUPLING")) return mode;
+    if (std::getenv("VTSIMNX_TRIAL_AUTO_ONLY")) return "auto_hvac";
     // Only passive moisture transport may follow the pressure/heat solve.
     if (!constants.pressureCalc || !constants.temperatureCalc ||
         constants.concentrationCalc || constants.moistEnthalpyEnabled ||
diff --git a/engine/solver/simulation_timestep_state.cpp b/engine/solver/simulation_timestep_state.cpp
index f32b663..57524e0 100644
--- a/engine/solver/simulation_timestep_state.cpp
+++ b/engine/solver/simulation_timestep_state.cpp
@@ -183,6 +183,7 @@ void advanceTimestep(TimestepStateUpdater& state,
         TimestepSolveMetrics stepMetrics;
         using State = beta_coupling::AutoHvac::State;
         const char* mode = std::getenv("VTSIMNX_BETA_COUPLING");
+        if (!mode && std::getenv("VTSIMNX_TRIAL_AUTO_ONLY")) mode = "auto_hvac";
         const bool automatic = mode && std::string_view(mode) == "auto_hvac";
         const bool eligible = automatic && constants.pressureCalc && constants.temperatureCalc &&
                               !constants.moistEnthalpyEnabled;
```

SHA-256。気象配信元での更新や圧縮方式の変更があり得る。ERA5は生成時間を除くため json.dumps(data["hourly"], sort_keys=True).encode() を対象とした。

```
bd90961a1cccd6ab4f0bdb6a162c9a5003435784cac28244b9a2b4dcafe71a20  solar25.hourly
949d2627a0ab2efe57cdf2bbb624724bebe5d9d9a13b42350bfb93c9ed4d0578  2024.gz
5194371285fe7901a056330289e534429660e22c953ba6ab86e2d0f5b8f4b914  2025.gz
df71400118b304ac1be735e20965fe11a81ac81f0d286d6a2c8222b1708aaf30  ac4.json
4655f394c55ec5bef84a1e3bde6fe406c6545e079d45ec3f3158ffff31d0d68c  05p.json
b6c47d6eade2d5a5f11d75b4e75d5162db724b213da00bf670df632b0185b2d4  05p-tight.json
905832ff0cd37da8e05623ab29dcdf12b3545f79550768d8ee5703da709d3a1e  ac4-tight.json
3984a5e2c977fdd8a1e08f92faa2876fd4cc9cc345b84e5213318c603a12f14a  solver-base
d4c8770149dd3a850bb4e2933c4acda1468b3ebfb6ff7bd8fbf99c43692b903e  solver-numeric
```
