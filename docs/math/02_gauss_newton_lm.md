# Gauss–Newton 法と LM 法（圧力計算）

[目次](README.md)　|　前：[Newton 法](01_newton.md)　|　次：[PTX 行列](03_ptx.md)

圧力だけを解く計算の数学です。逐次法の圧力計算で使います。試す順番と合否の規範は[仕様 第七章 §6](../specification/07_ventilation.md#6-数値解法合否)、ファイルとの対応は[換気圧力求解の試行地図](../../engine/docs/pressure_solve_pipeline.md)です。

## 1. 残差

枝 $e$ が節点 $i$ から $j$ へ向かうとき、圧力差は高さ補正を含めて

```math
z_e=(p_i-\rho_i g h_i)-(p_j-\rho_j g h_j)
```

です。温度と湿度は固定なので、密度は定数です。未知圧の節点ごとに、流入を正とした収支を残差とします。

```math
r_i(p)=\sum_{e\to i}\frac{\dot m_e(z_e)}{\rho_0}-\sum_{e\leftarrow i}\frac{\dot m_e(z_e)}{\rho_0}
```

$\dot m/\rho_0$ で書くのは、許容値を m³/s のまま使うためです。体積収支を選んだときは $\dot m/\rho_0$ が体積流量 $q$ になります。

### ヤコビ行列の構造

接続行列を $B$（枝 $e$ の始点で +1、終点で −1）とすると、 $z=B^{\mathsf T}p+\text{定数}$、 $r=-B\,\dot m/\rho_0$ なので

```math
J=-B\,D\,B^{\mathsf T},\qquad D=\mathrm{diag}\left(\frac{1}{\rho_0}\frac{\partial\dot m_e}{\partial z_e}\right)
```

$D$ の要素は「その枝の通りやすさ」で、負になりません。したがって $-J$ は重み付きグラフラプラシアンです。対称で半正定値であり、すべての未知圧の節点が、 $D$ の正の枝を通って固定圧の節点につながっていれば正定値です。行 $i$ には、節点 $i$ と直接つながる節点の列だけが入ります。疎行列として扱えるのはこのためです。

### 流量式の微分

| 枝 | $q(z)$ | $\partial q/\partial z$ | 微小圧力差での扱い |
|---|---|---|---|
| 開口・圧損 | $\mathrm{sign}(z)\,K\sqrt{\lvert z\rvert}$ | $K/(2\sqrt{\lvert z\rvert})$ | $\lvert z\rvert$ が切替圧力 $\varepsilon_p$ 未満なら原点を通る直線 |
| 隙間 | $\mathrm{sign}(z)\,a\lvert z\rvert^{1/n}$ | $q/(n z)$ | 同上 |
| ファン | 3 本の直線を $\tanh$ で滑らかにつなぐ | 重みと直線の積の微分 | 平滑化の幅 $\tau$ |
| 固定流量・停止 | 定数 | 0 | — |

開口の微分は $z\to0$ で無限大になります。そのままでは割り算が破綻するので、 $\varepsilon_p$（既定 1e-10 Pa）より小さい範囲を直線に置き換えます。流量はつながりますが、傾きは継ぎ目で不連続です（開口では直線側が 2 倍）。微分がこのように跳ぶ点と、傾きが極端に大きい領域が、圧力計算で反復が増える主な原因です。

## 2. 最小二乗の形にする

未知数が $n$ 個、残差が $m$ 個で $m\ge n$ とし、次の関数を小さくします。

```math
f(p)=\tfrac12\lVert r(p)\rVert_2^2
```

残差をその場で一次式に置き換えると、更新量は線形最小二乗問題の解になります。これが Gauss–Newton 法です。

```math
\min_{\Delta p}\ \tfrac12\lVert r+J\,\Delta p\rVert_2^2
\quad\Longleftrightarrow\quad
J^{\mathsf T}J\,\Delta p=-J^{\mathsf T}r
```

$m=n$ で $J$ が正則なら、解は $\Delta p=-J^{-1}r$ で Newton 法と同じです。最小二乗の形にしておく利点は 2 つあります。

- 圧力の基準を決める行を加えて $m\gt n$ になっても、同じ手順で解ける（§5）
- $f$ が必ず減る向きになる。方向微分は $-\lVert J\Delta p\rVert_2^2\le0$ で、[Armijo 条件](01_newton.md#3-歩幅を縮める直線探索)にそのまま使える

### 正規方程式を作らない

$J^{\mathsf T}J$ を作ると条件数が 2 乗になります。大きな開口と微小な隙間が混ざる回路では $J$ の要素が何桁も違い、2 乗すると倍精度の桁が足りません。そこで $J=QR$ と分解し、 $R\,\Delta p=-Q^{\mathsf T}r$ を解きます。疎行列用の列の並べ替え（COLAMD）を使い、非ゼロの位置が変わらない間は並べ替えの結果を使い回します。

## 3. LM 法（Levenberg–Marquardt 法）

Gauss–Newton 法が進まないときは、更新量に罰則をつけます。

```math
\min_{\Delta p}\ \tfrac12\lVert r+J\,\Delta p\rVert_2^2+\tfrac{\lambda}{2}\lVert S\,\Delta p\rVert_2^2
\quad\Longleftrightarrow\quad
(J^{\mathsf T}J+\lambda S^2)\,\Delta p=-J^{\mathsf T}r
```

$S$ は対角行列で、 $S_j$ は $J$ の第 $j$ 列の長さです。圧力の感度は節点ごとに桁が違うため、感度の大きさでそろえてから減衰をかけます。

- $\lambda\to0$ では Gauss–Newton 法に一致し、解の近くで速く収束します。
- $\lambda$ が大きいと $\Delta p\approx-\lambda^{-1}S^{-2}J^{\mathsf T}r$ となり、最急降下の向きへ小さく進みます。遅いものの、 $f$ は減ります。
- $\lambda\gt 0$ なら係数行列は必ず正定値で、 $J$ が特異に近くても更新量が決まります。

直線探索が「向きは変えずに長さだけ縮める」のに対し、LM 法は $\lambda$ によって向きも変えます。

### 解き方

ここでも正規方程式は作りません。列をそろえた $\hat J=JS^{-1}$ の下に対角行列を継ぎ足し、QR 分解で解きます。

```math
\min_{\delta}\left\lVert
\begin{pmatrix}\hat J\\ \sqrt{\lambda}\,I\end{pmatrix}\delta+
\begin{pmatrix}r\\ 0\end{pmatrix}\right\rVert_2,\qquad \Delta p=S^{-1}\delta
```

### λ の決め方

一次近似から予想した減少量と、実際の減少量の比を見ます。

```math
\rho=\frac{f(p)-f(p+\Delta p)}{-r^{\mathsf T}J\Delta p-\tfrac12\lVert J\Delta p\rVert_2^2}
```

$\rho$ が 1 に近ければ一次近似が合っているので減衰を弱め、小さければ強めます。現在の値は次のとおりです。

| 状況 | 処理 |
|---|---|
| 開始 | $\lambda=10^{-4}$ |
| $\rho\gt 0.75$ | 採用し、 $\lambda$ を 1/4 にする（下限 $10^{-16}$） |
| $0.25\le\rho\le0.75$ | 採用し、 $\lambda$ は変えない |
| $10^{-4}\lt \rho\lt 0.25$ | 採用し、 $\lambda$ を 2 倍にする |
| $\rho\le10^{-4}$、または $f$ が減らない | 不採用。圧力を戻し、 $\lambda$ を 10 倍にする |
| $\lambda\gt 10^{12}$ | 打ち切る |
| 減少が $f$ の $10^{-12}$ 倍以下の状態が 3 回続く | 停滞として打ち切る |
| 更新量が丸めで 0 になる | 1 度だけ $\lambda=10^{-16}$ で試し、だめなら打ち切る |

### 最後の仕上げ

減衰が残っていると、解の直前で進みが遅くなり、厳しい目標に届かないことがあります。そこで反復上限の最後の 1 回は $\lambda=0$ で解きます。通常の圧力計算では、減衰が開始値より弱まっていない場合に限り、最後から 3 回目までを候補にします。この仕上げで $f$ が減らなければ元の点に戻し、減衰つきの反復を続けます。

## 4. Gauss–Newton 法と LM 法の使い分け

| | Gauss–Newton 法 | LM 法 |
|---|---|---|
| 行き過ぎへの対処 | 歩幅を半分にする | $\lambda$ を増やす |
| 特異に近い $J$ | 階数が足りなければ中止 | 減衰で更新量が決まる |
| 1 反復の費用 | QR 1 回。並べ替えを再利用 | 行が $n$ 本増えた QR 1 回 |
| 役割 | 最初に試す | 目標に届かないとき、続きから試す |

目標は残差の最大値が 0.1·ε_v 以下です。目標に届いたかどうかと、[物理合否](../specification/07_ventilation.md#61-物理合否)は別に判定します。

以前は Ceres Solver の信頼領域法を予備として使っていました。v2.4.0 で自作の LM 法に置き換え、外部ライブラリへの依存をなくしました。

## 5. 圧力の基準がない回路

固定圧の節点につながらない成分では、全体の圧力に同じ値を足しても流量が変わりません。 $J$ に $J\mathbf 1=0$ となる向きがあり、特異です。成分ごとに 1 節点を選び、その初期値 $p_a^0$ に留める行を 1 本加えます（ゲージ）。

```math
r_{\mathrm{gauge}}=p_a-p_a^0
```

収支の行は総和が常に一定なので、独立な行は $n-1$ 本です。ゲージを加えると $n$ 本になり、解が 1 つに決まります。固定流量の出入りが釣り合っていれば、収支とゲージは同時に 0 にできるので、ゲージは流量に影響しません。釣り合っていなければ残差が残り、物理合否で不合格になります。

## 6. 流量も未知数にする

通りやすさ $\partial q/\partial z$ が何桁も違う回路では、圧力だけの未知数では $J$ の条件が悪くなります。受動枝だけの回路では、枝ごとに補助の未知数 $v_e$ を加えます。

```math
\begin{aligned}
&\sum_e \pm\, C_e\,v_e+\text{固定流量}=0 &&\text{（節点の収支。流量について折れ線）}\\
&C_e\left(z_e(p)-\phi(v_e)\right)=0 &&\text{（枝の式）}
\end{aligned}
```

$\phi$ は流量から圧力差を求める逆関数です。元の式では $z\to0$ で微分が無限大でしたが、逆関数 $z=v\lvert v\rvert$ の微分は $2\lvert v\rvert$ で 0 に近づくだけです。困難な点が反対側へ移るので、圧力だけでは進まない回路が解けることがあります。得られた圧力から元の流量式で流量を計算し直し、合否を判定します。

## 7. ファンのある回路：1 節点ずつ解く

1 つの節点の圧力だけを動かすと、流出の合計はその圧力について単調に増えます。ほかの節点を止めれば、根は二分法で必ず挟めます。全節点を順に直すことを繰り返し（非線形 Gauss–Seidel 法）、Newton 法の初期値にします。この反復は確実ですが、遠くの節点への伝わりが遅いので、仕上げは Newton 法と LM 法に任せます。

## 8. それでも解けないとき

| 方法 | 数学的な意味 |
|---|---|
| スーパーノード | 通りやすさが桁違いに大きい枝でつながる節点をまとめ、代表圧の小さい回路を先に解く。全体の圧力分布と、内部の微小な圧力差を分けて初期値を作る |
| 開口流量の混合形式 | §6 と同じ考えを、開口だけに適用する |
| 風圧継続 | 固定圧を $p(\theta)=p_{\mathrm{prev}}+\theta(p_{\mathrm{target}}-p_{\mathrm{prev}})$ として $\theta$ を 0 から 1 へ刻み、直前の解を次の初期値にする（ホモトピー法）。分割は 8、32、128 |

どれも初期値を作り直す工夫で、方程式や許容値は変えません。

## 9. 圧力の誤差と流量の誤差

残差 $\delta r$ が残るときの圧力の誤差は、おおよそ $\delta p\approx J^{-1}\delta r$ です。弱い隙間だけでつながる節点では $J$ が小さく、流量が許容内でも圧力は大きくずれ得ます。逆に、通りやすい枝では圧力差のわずかな誤差が流量の大きな誤差になります。

このため、連成反復で圧力だけが落ち着かないときは、許容値を緩めるのではなく、残差の目標を $\min(10^{-13},\,0.1\varepsilon_v)$ まで下げて圧力を決め直します（[仕様 §6.8](../specification/07_ventilation.md#68-連成反復での精密化)）。

## 10. 実装

| 内容 | 場所 |
|---|---|
| Gauss–Newton 法・LM 法 | [`pressure_newton.cpp`](../../engine/solver/core/ventilation/pressure_newton.cpp) |
| 試行の順番 | [`pressure_search.cpp`](../../engine/solver/core/ventilation/pressure_search.cpp) |
| 流量式と微分 | [`flow_curve.h`](../../engine/solver/core/ventilation/flow_curve.h)、[`flow_jacobian.h`](../../engine/solver/core/ventilation/flow_jacobian.h) |
| 残差の組立とゲージ | [`pressure_native_constraints.h`](../../engine/solver/core/ventilation/pressure_native_constraints.h) |
| 流量も未知数にする形 | [`pressure_mixed_passive.cpp`](../../engine/solver/core/ventilation/pressure_mixed_passive.cpp)、[`pressure_solver_mixed_opening.cpp`](../../engine/solver/core/ventilation/pressure_solver_mixed_opening.cpp) |
| 1 節点ずつの求解 | [`pressure_coordinate_fan.cpp`](../../engine/solver/core/ventilation/pressure_coordinate_fan.cpp) |
| 単体テスト | [`test_pressure_newton_standalone.cpp`](../../engine/solver/tests_cpp/test_pressure_newton_standalone.cpp)、[`test_flow_math.cpp`](../../engine/solver/tests_cpp/test_flow_math.cpp) |
