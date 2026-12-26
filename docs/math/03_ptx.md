# PTX 行列

[目次](README.md)　|　前：[Gauss–Newton 法と LM 法](02_gauss_newton_lm.md)　|　次：[混合相補性問題](04_complementarity.md)

圧力 $P$、温度 $T$、絶対湿度 $X$ を同時に解くときのヤコビ行列を、ここでは PTX 行列と呼びます。適用条件の規範は[仕様 第六章 §4.4](../specification/06_coupling.md#44-圧力温度湿度の同時求解)、選択の実装は[解法の自動選択](../../engine/docs/auto_hvac.md)です。

## 1. なぜ同時に解くか

逐次法は、圧力・熱・湿気を順に解いて繰り返します。1 回の費用は小さいものの、互いの影響は次の反復でしか伝わりません。同時求解では「温度が 1 K 上がると浮力がどれだけ変わり、流量がどう動くか」を微分として行列に入れるので、連成が強くても少ない反復で済みます。

例として、高さ 0.5 m と 2.5 m に有効開口面積 0.01 m² の開口があり、外気 0 ℃、外皮 50 W/K、発熱 1000 W の室を定常で解きます。解は室温 15.804 ℃、室圧 −1.0202 Pa です。

| 方法 | 開始 | 反復 | 収束のしかた |
|---|---|---:|---|
| $P$・ $T$ の Newton 法 | 0 Pa、5 ℃ | 4 | 残差が 2 次収束で許容値（1e-9 kg/s、1e-5 W）以下 |
| 圧力と熱を交互に解く | 5 ℃ | 12 | 温度の変化が毎回約 −0.096 倍（1e-9 K 未満まで） |

この室では連成が弱く、交互に解いても十分に収束します。全館空調のように風量・吹出温度・負荷が互いに効く場合や、縮小率の大きさが 1 に近い場合に、差が大きくなります。

## 2. 残差

未知数を圧力 $p$ [Pa]、温度 $T$ [℃]、絶対湿度 $x$ [kg/kg(DA)] とします。流量 $\dot m_e$ は枝の向きを正とし、両端の $p,T,x$ の関数です。

```math
\begin{aligned}
R^P_i&=\sum_{e}\pm\,\dot m_e
&&\text{空気 [kg/s]。流出を正}\\
R^T_i&=\sum_j G_{ij}(T_i-T_j)+\frac{C_i}{\Delta t}(T_i-T_i^n)+\sum_{e\to i}\lvert\dot m_e\rvert\,(h_i-h_{\mathrm{up}(e)})-H_i
&&\text{熱 [W]}\\
R^X_i&=\frac{M_i}{\Delta t}(x_i-x_i^n)+\sum_{e\leftarrow i}\lvert\dot m_e\rvert\,x_i-\sum_{e\to i}\lvert\dot m_e\rvert\,x_{\mathrm{up}(e)}+\sum_j K_{ij}(x_i-x_j)-g_i
&&\text{水分 [kg/s]}
\end{aligned}
```

$h$ は乾き空気 1 kg あたりの比エンタルピー、 $\mathrm{up}(e)$ は実際の流れの上流側です。顕熱方式では $h=c_pT$、湿り空気方式では $h=c_pT+x(L_v+c_{pv}T)$ で、後者には水蒸気の貯留も加わります。熱の移流は流れ込む側の節点だけに入ります。空気の収支が成り立つとき、流出側の $\dot m h_i$ と打ち消し合うからです。

## 3. ブロック構造

```math
\begin{pmatrix}
J_{PP}&J_{PT}&J_{PX}\\
J_{TP}&J_{TT}&J_{TX}\\
J_{XP}&J_{XT}&J_{XX}
\end{pmatrix}
\begin{pmatrix}\Delta p\\ \Delta T\\ \Delta x\end{pmatrix}
=-\begin{pmatrix}R^P\\ R^T\\ R^X\end{pmatrix}
```

| ブロック | 意味 | 0 になる条件 |
|---|---|---|
| $J_{PP}$ | 圧力差で流量が変わる | — |
| $J_{PT}$ | 温度で浮力と密度が変わる | 全枝が固定流量 |
| $J_{PX}$ | 湿度で密度が変わる | 密度に湿度を含めない（`ventilation_density` の既定） |
| $J_{TP}$ | 流量が変わって運ぶ熱が変わる | — |
| $J_{TT}$ | 伝熱、蓄熱、移流 | — |
| $J_{TX}$ | 水蒸気が熱を運ぶ | 顕熱方式（既定） |
| $J_{XP}$、 $J_{XT}$ | 流量と、コイル・熱交換器の状態で水分収支が変わる | — |
| $J_{XX}$ | 水分の移流、貯留、湿気伝達 | — |

この 0 の並びから、どこまで同時に解く必要があるかが決まります。

- **顕熱方式で、密度に湿度を含めない場合（PT）** $J_{PX}=J_{TX}=0$ なので、行列はブロック下三角です。 $P$ と $T$ だけで閉じるので先に解き、その流量で $x$ を 1 回解けば、3 つを同時に解いたのと同じになります。
- **湿り空気方式、または密度に湿度を含める場合（縮約 PTX）** $J_{TX}$ か $J_{PX}$ が残ります。 $x$ を解かずに $P$・ $T$ を決めることはできません。

### 流量の微分

圧力差を $z$、上流の乾き空気密度を $\rho_{da}$、流量係数に使う密度を $\rho_K$ とすると、圧力駆動の枝では $\dot m=\rho_{da} q(z;\rho_K)$ です。上流が $i$ のとき、 $i$ 側の温度による微分は 3 項の和になります。

```math
\frac{\partial\dot m}{\partial T_i}=
\underbrace{-\rho_{da}\frac{\partial q}{\partial z}\,g h_i\frac{\partial\rho_i}{\partial T_i}}_{\text{浮力}}
+\underbrace{q\,\frac{\partial\rho_{da}}{\partial T_i}}_{\text{運ぶ質量}}
-\underbrace{\frac{\dot m}{2\rho_K}\frac{\partial\rho_K}{\partial T_i}}_{\text{開口・圧損の係数}},
\qquad \frac{\partial\rho}{\partial T}=-\frac{\rho}{T+273.15}
```

第 3 項は、開口・圧損の流量が $\rho_K^{-1/2}$ に比例することから出ます。隙間とファンは係数を体積流量で与えるので、第 3 項がありません。固定流量では全項が 0 です。湿度による微分も同じ 3 項で、密度の微分を $\partial\rho/\partial x$ に置き換えます。

### 移流の微分

$i$ から $j$ へ流れる枝が、 $j$ の熱収支に与える項は $\dot m(h_j-h_i)$ です。

```math
\mathrm{d}\left[\dot m(h_j-h_i)\right]=(h_j-h_i)\,\mathrm{d}\dot m+\dot m\,\mathrm{d}h_j-\dot m\,\mathrm{d}h_i,
\qquad \mathrm{d}h=(c_p+c_{pv}x)\,\mathrm{d}T+(L_v+c_{pv}T)\,\mathrm{d}x
```

第 1 項が $J_{TP}$ と、浮力を通じた $J_{TT}$ の一部になります。逐次法が次の反復まで持ち越すのは、この項です。流れの向きが変わると、受け取る節点が替わり、入れる行も替わります。そのため、反復ごとに向きを見て行を組み直します。

## 4. 壁体の温度を消去する

住宅のモデルでは、温度の未知数の大半が壁の内部と表面です。壁の節点は流量に関係せず、係数も一定なので、先に消去できます。換気に接する節点を $R$、壁を $W$ とします。

```math
\begin{pmatrix}A_{RR}&A_{RW}\\ A_{WR}&A_{WW}\end{pmatrix}
\begin{pmatrix}T_R\\ T_W\end{pmatrix}=\begin{pmatrix}b_R\\ b_W\end{pmatrix}
\;\Longrightarrow\;
\underbrace{(A_{RR}-A_{RW}A_{WW}^{-1}A_{WR})}_{\text{Schur 補完}}T_R=b_R-A_{RW}A_{WW}^{-1}b_W
```

解いた後に $T_W=A_{WW}^{-1}(b_W-A_{WR}T_R)$ で復元します。 $A_{WW}$ の分解と $A_{WW}^{-1}A_{WR}$ は壁の構成と時間刻みだけで決まるので、時間段階をまたいで使い回せます。発熱や前時刻の温度が変わったときは、右辺だけを解き直します。詳しくは[線形方程式 §4](05_linear_algebra.md#4-schur-補完)を見てください。

## 5. 水分を消去する（縮約 PTX）

$y=(p,T_R)$ とします。 $y$ を与えると水分収支から $x$ が決まるので、 $x=x(y)$ と書けます。これを空気と熱の残差に代入すれば、未知数は $y$ だけになります。

```math
\hat R(y)=R(y,x(y)),\qquad
\hat J=\frac{\partial R}{\partial y}+\frac{\partial R}{\partial x}\frac{\mathrm{d}x}{\mathrm{d}y},
\qquad \frac{\mathrm{d}x}{\mathrm{d}y}=-J_{XX}^{-1}J_{Xy}
```

これは PTX 行列の Schur 補完 $J_{yy}-J_{yX}J_{XX}^{-1}J_{Xy}$ と同じものです。 $x$ を固定して無視しているのではなく、 $y$ に追従する $x$ の変化を正確に含めています。

### 密度が湿度によらない場合

流量が $x$ に無関係なので、水分収支は $x$ について線形です。 $A_X x=b_X$ を疎 LU 分解で 1 回解き、同じ分解で右辺を取り替えて $\mathrm{d}x/\mathrm{d}y$ の各列を求めます。

### 密度が湿度による場合

流量が $x$ にもよるので、水分収支は非線形です。 $y$ と、いまの $x$ から決まる流量で水分の連立方程式を解いた結果を $F(y,x)$ とすると、求める $x$ は不動点 $x=F(y,x)$ です。

```math
(I-F_x)\,\Delta x=F(y,x)-x,\qquad (I-F_x)\,\frac{\mathrm{d}x}{\mathrm{d}y}=F_y
```

左が $x$ を直す Newton 法、右が収束後の感度で、係数行列は同じです。右の式は不動点の式を $y$ で微分すると得られます（陰関数の微分）。

### 冷却コイル

除湿しているコイルの吹出湿度は、吸込の温湿度・吹出温度・風量の非線形関数 $x_{\mathrm{out}}=\Phi(\cdot)$ です。凝縮量を $d\ge0$ とすると、水分の解は $d$ について線形です。

```math
x=x_0-V\,d,\qquad d_k=\dot m_k\left(x_{\mathrm{in},k}-\Phi_k\right)
```

$x_0$ は凝縮なしの解、 $V$ は各コイルに単位量の凝縮を与えたときの応答です。台数分の小さな連立方程式を $d$ について Newton 法で解き、 $\Phi$ の微分は機器モデルの中心差分で求めます。コイルの式を別に書き写さないので、機器モデルを直せばここにも反映されます。

## 6. 機器の行

節点の収支だけでは空調機の吹出温度が決まりません。次の行を加えるか、置き換えます。

### 設定温度を保つ空調機

空調機の節点は質量を持たず、自分の熱収支が吹出温度を決めません。その行を設定温度の条件に置き換えます。

```math
T_{\mathrm{room}}-T_{\mathrm{set}}=0
```

室の熱収支の行はそのまま残します。室温が固定されるので、室の熱収支を満たすように吹出温度が決まります。この行には対角成分がありません。対称性も失われるので、熱の行列に Cholesky 分解は使えず、LU 分解で行を入れ替えながら解きます。

### ダクト機のファン

必要顕熱 $Q$ [W] とファンの速度比 $s$ を未知数に加えます。 $\sigma$ は暖房で 1、冷房で −1、 $T_a$ は還気、 $T_b$ は吹出の温度です。

```math
\begin{aligned}
R_Q&=Q-\sigma\,\dot C_{\mathrm{fan}}(p,T,s)\,(T_b-T_a)=0\\
R_s&=Q_{\mathrm{rtd}}\,s-\min\left(Q_{\mathrm{rtd}},\ \max(Q_{\min},Q)\right)=0
\end{aligned}
```

$\dot C_{\mathrm{fan}}$ は風量に比熱を掛けた値です。顕熱方式では基準密度と実際の体積流量から、湿り空気方式では乾き空気の質量流量と平均湿度の比熱から求めます。行列は次の形になります。

```math
\begin{pmatrix}
J_{PP}&J_{PT}&0&J_{Ps}\\
J_{TP}&J_{TT}&0&J_{Ts}\\
\partial R_Q/\partial p&\partial R_Q/\partial T&1&\partial R_Q/\partial s\\
0&0&-\pi'&Q_{\mathrm{rtd}}
\end{pmatrix}
\begin{pmatrix}\Delta p\\ \Delta T\\ \Delta Q\\ \Delta s\end{pmatrix}
```

$\pi'$ は $\min$・ $\max$ の傾きで、比例域では 1、上下限では 0 です。この行の数学は[次の章](04_complementarity.md#4-ファンの速度比上下限への射影)で扱います。速度比が $s$ のとき、ファン曲線は風量が $s$ 倍、圧力が $s^2$ 倍になります。速度による流量の微分は、曲線を幅 $10^{-6}$ だけ動かした差分で求めます。

顕熱方式で能力が上限に達したときは、設定温度の行を $Q=Q_{\max}$ に置き換え、室温を自由にします。このとき $R_Q$ には、除湿を含む実際の処理熱量を使います。湿り空気方式の能力上限は外側の空調制御で扱います。

### 熱交換換気

給気と排気の出口に境界の行を置きます。小さい方の質量流量を $\dot m_{\min}$ とすると、給気側は

```math
T_{SA}=(1-f)\,T_{OA}+f\,T_{RA},\qquad f=\eta\,\frac{\dot m_{\min}}{\dot m_{SA}}
```

で、 $f$ が流量の関数なので $J_{TP}$ にも成分が出ます。 $\dot m_{\min}$ の入れ替わりや逆流では微分が不連続になり、いまの側の微分を使います。

## 7. 大きさと計算量

消去した後の行列は小さく、しかも密なので、密行列の LU 分解で解きます。費用は未知数の 3 乗に比例します。縮約 PTX では、残した $P$・ $T$ の合計と、水分の未知数を、それぞれ 64 以下に限っています。この 64 は密行列で得をする範囲の目安で、数学的な上限ではありません。

| 段階 | 変わるとき | 使い回すもの |
|---|---|---|
| 壁の分解 $A_{WW}^{-1}A_{WR}$ | 壁の構成・時間刻み・係数 | 時間段階をまたいで再利用 |
| 壁の行の係数（縮約 PTX） | 熱の枝の係数・有効無効 | 変わらない間は組み立てず、空気に接する行と右辺だけを更新 |
| 壁の右辺 | 発熱・前時刻の温度・境界温度 | 同じ時間段階の再計算で再利用 |
| 水分の分解 | 流量 | 同じ候補の応答計算で再利用 |
| 縮約した密行列 | 毎反復 | なし |

## 8. 採用しない場合

ダクト機を含む縮約 PTX では、まずファンの速度を未知数に含めて解きます。成立しなければ、速度を固定した縮約 PTX を試します。それもだめなら逐次法で解きます。同時求解の不成立は計算の失敗ではなく、解き方の切替です。

採用した場合も、外側の空調判定と受理検査は逐次法と同じものを通ります。凝縮量やダクト機の境界条件が変われば、新しい条件で再び同時求解を試します。

## 9. 用語

| 呼び名 | 中身 | 環境変数・ログの名前 |
|---|---|---|
| PT | $P$・ $T$ を同時に解き、 $x$ は後で解く | `newton_direct`、`newton_hvac`、`auto_hvac` |
| 縮約 PTX | $x$ を消去して $P$・ $T$ を解く | `newton_moist_coupled` |
| 逐次法 | 圧力・熱・湿気を順に解いて反復する | `0`、`sequential_hvac` |

## 10. 実装

| 内容 | 場所 |
|---|---|
| 残差とヤコビ行列 | [`dry_coupling.cpp`](../../engine/solver/core/dry_coupling.cpp) `Model::evaluate`、`addTransport` |
| 流量の微分 | 同 `evaluateFlow` |
| 移流熱の微分 | [`moist_transport_jacobian.h`](../../engine/solver/core/thermal/moist_transport_jacobian.h) |
| 壁の消去 | [`thermal_schur.h`](../../engine/solver/core/thermal/thermal_schur.h) |
| 水分の消去と感度 | `dry_coupling.cpp` `restoreReducedHumidity`、`waterResponse` |
| コイルの凝縮 | [`reduced_coil_water.h`](../../engine/solver/core/humidity/reduced_coil_water.h) |
| ファンと能力の行 | `dry_coupling.cpp` `evaluateDuctFan`、`evaluateReducedDuct`、`addCoilConstraint`、`applyDuctSpeedRow` |
| 速度固定への切替 | [`simulation_inner_coupling.cpp`](../../engine/solver/simulation_inner_coupling.cpp) `tryCoupledPrediction` |
| 単体テスト | [`test_dry_coupling.cpp`](../../engine/solver/tests_cpp/test_dry_coupling.cpp)、[`test_moist_pt_balance.cpp`](../../engine/solver/tests_cpp/test_moist_pt_balance.cpp)、[`test_moist_transport_jacobian.cpp`](../../engine/solver/tests_cpp/test_moist_transport_jacobian.cpp) |
