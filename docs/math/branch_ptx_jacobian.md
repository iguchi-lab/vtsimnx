# vtsimNX v2.8.2　回路網の枝から縮約PTX・空調ヤコビアンまで

[教材09をColabで開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/09_branch_matrix.ipynb) ｜ [ノートブック](../../tutorials/math_solver/09_branch_matrix.ipynb) ｜ [実行記録](../records/branch_matrix_lesson.md)

対象は [リリース時の実装](https://github.com/iguchi-lab/vtsimnx/tree/8a258cc48f1d3134c083ba5906af0bf28eaca515)。以下では、ある時刻・ある運転状態での線形化を扱う。式は行の定数倍や並べ替えを省き、熱は W、水分は kg/s、空気は乾き空気質量流量にそろえた。記号 `A` は空調変数群、 $A_o$ は開口面積を表す。

本書でいう **PTXA行列** は、空気・熱・水分収支と空調制御の連成系の縮約ヤコビ行列である。以下ではまず縮約前の連成系を示し、枝ごとの解析偏微分が縮約後にどう残るかを追う。[三つの呼び名の違い](../principles/09.md#ptxa行列とは) ｜ [Schur 補元](../principles/10.md) ｜ [切替点の一般化ヤコビ行列](../principles/11.md)

## 1　行は収支式、列は変化させる量

$P$ は節点圧力 [Pa]、 $T$ は温度 [℃]、 $X$ は絶対湿度 [kg/kg(DA)]。残差は流出・蓄積を正、外からの供給を負とする。空調の設定温度行などは拘束式そのものを残差とする。 $J_{TP}$ は「圧力を変えたときの熱収支の変化」である。

```math
\begin{bmatrix}
J_{PP}&J_{PT}&J_{PX}&J_{PA}\\
J_{TP}&J_{TT}&J_{TX}&J_{TA}\\
J_{XP}&J_{XT}&J_{XX}&J_{XA}\\
J_{AP}&J_{AT}&J_{AX}&J_{AA}
\end{bmatrix}
\begin{bmatrix}\delta P\\
\delta T\\
\delta X\\
\delta A\end{bmatrix}
=-\begin{bmatrix}R_P\\
R_T\\
R_X\\
R_A\end{bmatrix}.
```

これは依存関係を見るための展開形。実装では壁体の内部温度と、適用可能な場合の水分を消去する。空調の拘束式には、熱・水分の既存行を置換するものと、ダクトのように行と列を追加するものがある。既知の外気条件、前時刻値、固定指令に対する未知数列はない。

|要素|残差への寄与|主な直接微分（縮約前）|
|---|---|---|
|開口、隙間、圧損、ファン|空気収支と下記の移流|PP、浮力・密度によるPT、湿度依存時PX、可変速度時PA|
|指定風量|空気収支に定数、熱・水分を輸送|流量微分ゼロ。輸送のTT、XX、湿り空気のTXは残る|
|顕熱移流|受流側の熱収支|TT、流量経由でTP・TT・TX・TA|
|エンタルピー移流|受流側の熱収支|上記に加え、直接のTX|
|水分移流|流出と流入|XX、流量経由でXP・XT・XX・XA|
|熱伝導、対流、線形放射、顕熱容量|熱収支|TT|
|固定発熱・固定発湿|指定先の熱・水分収支|定数源はゼロ。水蒸気注入熱にはTTあり|
|人体発熱|室、表面の熱収支と室の水分収支|TT、XT|
|湿気伝達・蓄湿|水分収支|XX。移動熱を連成する場合はTT、TXも発生|
|空調、熱交換換気|制御行、出口境界、処理熱、速度指令|適用する状態に応じ既存行を置換または追加|

## 2　換気枝5種類と圧力行

枝の定義方向を $i\to j$ とする。節点の基準圧力に高さ補正を加えた差圧は

$$
z=(p_i-\rho_i g h_i)-(p_j-\rho_j g h_j),\qquad
dz=dp_i-dp_j-gh_i\,d\rho_i+gh_j\,d\rho_j.
$$

風圧は境界圧力に含めて扱う。密度の温度微分は $\rho_T=-\rho/(T+273.15)$。湿度依存密度を使う場合は $d\rho=\rho_TdT+\rho_XdX$ とし、圧力用密度と輸送用乾き空気密度を区別する。

### 2.1　開口・隙間・圧力損失

```math
q=K F_b(z),\quad F_b(z)=
\begin{cases}
\operatorname{sgn}(z)|z|^b& |z|\ge\epsilon\\
\epsilon^{b-1}z& |z|<\epsilon
\end{cases},\qquad
F'_b(z)=
\begin{cases}
b|z|^{b-1}& |z|\ge\epsilon\\
\epsilon^{b-1}& |z|<\epsilon .
\end{cases}
```

|型|$K$|$b$|
|---|---|---|
|`simple_opening`|$\alpha A_o\sqrt{2/\rho_K}$|$`1/2`$|
|`gap`|$a$|$`1/n`$|
|`pressure_loss`|$A_o\sqrt{2/(\rho_K k_{\rm total})}$|$`1/2`$|

$k_{\rm total}$ は直接指定、または $\lambda L/D+\sum\zeta$。差圧ゼロ近傍では線形化区間の傾きを使い、流量ゼロでも感度を残す。

$$
dq=KF'_b\,dz+F_b\,dK,\qquad
dK=-\frac{K}{2\rho_K}d\rho_K
$$

右の式は開口・圧損で風上密度を使う場合。係数固定なら $dK=0$。係数の風上は差圧符号、輸送の風上は流量符号で決まる。

### 2.2　`fan` と `fixed_flow`

ファンの抵抗圧を $d=-z$ とする。通常の非退化な特性点では、中高圧・低圧の直線を

$$
f_2=q_1\frac{d-p_{\max}}{p_1-p_{\max}},\qquad
f_3=q_1+(q_{\max}-q_1)\frac{d-p_1}{-p_1}
$$

とする。 $S(a)=[1+\tanh((d-a)/\tau)]/2$ とし、 $H=S(p_{\max}+\tau), M=S(p_1+\tau), L=S(\tau)$ とおく。

$$
q=M(1-H)f_2+L(1-M)f_3+(1-L)q_{\max}.
$$

$S$ の $d$ 微分は $`2S(1-S)/\tau`$。各重みと直線の両方を積の微分で扱う。 $q_z=-q_d$。速度比 $s$ が未知数なら風量特性点を $s$ 倍、圧力特性点を $s^2$ 倍し、境界の移動も含む $q_s$ を加える。停止・退化点では実装の保護式を使う。

`fixed_flow` は $q=q_{\rm schedule}$。無効枝ならゼロ。`fan` でも風量が指定された枝では固定風量が優先される。外側の操作で指令が変わっても、一回の固定指令での求解では $dq=0$。

### 2.3　質量流量と局所行列

$`m=\rho_*q`$、 $`dm=\rho_*dq+q\,d\rho_*`$。既定の質量収支では圧力駆動枝に風上乾き空気密度を使う。指定風量と体積収支モードの輸送では $`\rho_*=1.2`$ kg/m³。連成式は体積収支でも基準密度を掛けた表現を使える。

```math
(R_{P_i},R_{P_j})\mathrel{+}=(m,-m),\qquad
J_{PP}^{(e)}=m_z\begin{bmatrix}1&-1\\
-1&1\end{bmatrix}.
```

温度・湿度・速度の各列も上段に $+m_u$、下段に $-m_u$ を加える。固定圧力節点はその行・列を作らない。

## 3　同じ枝が熱と水分を運ぶ

正流を仮定。逆流なら上流・下流を交換して正の流量で読み替える。圧力行と輸送行で同じ質量流量を使う。

**受流側の熱収支**

$$
R_{T_j}\mathrel{+}=m(h_j-h_i),\quad
dR_{T_j}=(h_j-h_i)dm+m(dh_j-dh_i).
$$

顕熱方式では $h=c_{pa}T$。湿り空気方式では

$$
h=1006T+(2500800+1846T)x,\qquad
dh=(1006+1846x)dT+(2500800+1846T)dx.
$$

第1項は風量変化、第2項は空気状態の変化。熱の移流は受流側の差分であり、伝導枝のような対称な2行を加えない。

**水分収支**

$$
(R_{X_i},R_{X_j})\mathrel{+}=(mx_i,-mx_i),\qquad
d(mx_i)=x_i\,dm+m\,dx_i.
$$

蓄湿も発湿もない特定の混合節点では、空気収支を使って $R_{X_j}-x_j R_{P_j}$ に変換する。すると流入項は $m(x_j-x_i)$、流出項は消える。零流量では正方向の片側微分を使う。保持行や制御行などは別扱いとなる。

### 例　固定風量でもヤコビアンは残る

室 $i$ から室 $j$ へ 100 m³/h、標準密度、 $T_i=30$ ℃、 $T_j=25$ ℃。 $m=1/30$ kg/s。顕熱方式の $R_{T_j}$ は $-167.67$ W、つまり室 $j$ への流入熱は 167.67 W。圧力列はゼロでも、直接の温度列は $(-33.53,+33.53)$ W/K となる。水分の $x_i$ 列も流出側 $+1/30$、流入側 $-1/30$ となる。

圧力駆動の開口に置き換え、同じ流量が線形化区間外の $z=4$ Pa で成立すると、密度と状態を固定した圧力偏微分は $m_z=m/(2z)=0.004167$ kg/(s Pa)。熱行の $p_i$ 列は $-20.96$ W/Pa、 $p_j$ 列は $+20.96$ W/Pa に変わる。

## 4　熱枝2種類とビルダーが展開する要素

### 4.1　`conductance`

$Q_{ij}=G(T_i-T_j)$ を $i$ から $j$ への熱流とする。

```math
(R_{T_i},R_{T_j})\mathrel{+}=(Q_{ij},-Q_{ij}),\qquad
J_{TT}^{(e)}=G\begin{bmatrix}1&-1\\
-1&1\end{bmatrix}.
```

- 壁体伝導なら $G=\lambda A_o/L$、面間の熱貫流なら入力の定義に応じて $G=UA_o$。表面熱抵抗を別枝で持つ場合は同じ抵抗を重ねない。
- 室内対流なら $G=\alpha_c A_o$。室内長波放射は面積比例モデルの等価な面間係数 $G_{ij}=\alpha_r A_iA_j/\sum_k A_k$ で読める。中間節点で表した場合も消去後の関係は同じ。
- 固定境界 $T_j$ に対しては $G$ を対角に、 $GT_j$ を右辺に入れる。係数が試行中一定なら $dG$ はない。仮に温度依存化するなら $(T_i-T_j)dG$ が追加で必要になる。

### 4.2　熱容量

前時刻値 $T_i^n$ を既知とする後退オイラー法。 $R_{T_i}\mathrel{+}=C_i(T_i-T_i^n)/\Delta t$、対角は $C_i/\Delta t$。通常の熱枝でも前時刻側は未知数でない。`thermal_mass` に体積が伴う場合は空気分 $\rho_0c_{pa}V$ と残りの家具等に分ける。

湿り空気方式の専用 `air_capacity` では $M=\rho_0V$ として

$$
R_T^{\rm air}=\frac{M}{\Delta t}[h(T,x)-h(T^n,x^n)],\qquad
dR_T^{\rm air}=\frac{M}{\Delta t}[(1006+1846x)dT+h_v(T)dx],
\quad h_v(T)=2500800+1846T .
$$

実装は基準湿度での係数と湿度更新による補正に分ける。既存の容量枝に対しては乾き成分を保ち、水蒸気分だけ加える互換処理もある。

### 4.3　`heat_generation` と発湿源

正の指定熱流 $Q$ を始点から終点へ送れば $R_{T_i}$ に $+Q$、 $R_{T_j}$ に $-Q$。`void` からの発熱は受け側だけに入る。時刻ごとの指定値は反復中一定なので、直接のヤコビアンはゼロ。指定発湿 $g$ も $R_X$ に $-g$ を与える。湿り空気方式で外部から水蒸気として注入するときは $R_T$ に $-g h_v(T)$ が入り、一定の $g$ でも $J_{TT}$ に $-1846g$ が入る。

### 4.4　人体発熱は室温列を共有する分布熱源

標準値は $Q=106N$、 $Q_s=N\,\mathrm{clip}(62+3.6(24-T_r),0,106)$、 $Q_l=Q-Q_s$。 $b=-dQ_s/dT_r$ は線形域で $`3.6N`$ W/K、上下限でゼロ。顕熱の放射分配率を $f_r$ とすると面の配分は $w_k=f_r A_k/\sum A$、空気は $w_r=1-f_r$。対象面がなければ全量を室へ配分する。

|方式|熱残差への寄与|室温列への寄与|
|---|---|---|
|顕熱、空気・各面|$-w_k Q_s$|$+w_k b$|
|湿り空気、各面|$-w_k Q_s$|$+w_k b$|
|湿り空気、室空気|$-Q+(1-w_r)Q_s$|$-(1-w_r)b$|

湿り空気方式では全熱を室に入れて表面へ渡した分を引く。熱源の温度微分を全受け側で足すとゼロになる。これは人体全熱保存の確認に使える。水分行の室温列は両方式とも $-dg/dT_r$。

$$
g_{\rm dry}=Q_l/2501100,\quad g'_{\rm dry}=b/2501100,\qquad
g_{\rm wet}=Q_l/h_v(T_r),\quad g'_{\rm wet}=(b-1846g_{\rm wet})/h_v(T_r).
$$

例として2人、27 ℃、放射50%、対象面ありの場合、顕熱102.4 W、潜熱109.6 W。顕熱方式で室温列は空気に +3.6 W/K、面の合計に +3.6 W/K。湿り空気方式では空気に −3.6 W/K、面合計に +3.6 W/K。熱行の違いと水分行の寄与を合わせて読む。

## 5　水分・材料・凝縮

通常の水分行は次式。 $C_i^x$ は絶対湿度に対する貯湿容量、 $K_{ij}$ は湿気コンダクタンスである。実装は行をスケーリングし、拘束行を別に扱う。

$$
R_{X_i}=\frac{C_i^x}{\Delta t}(x_i-x_i^n)
+\sum_{\rm out}m x_i-\sum_{\rm in}m x_{\rm up}
+\sum_jK_{ij}(x_i-x_j)-g_i .
$$

貯湿で対角に $C_i^x/\Delta t$、線形湿気伝達で $J_{XX}$ に熱伝導と同形の $K_{ij}[1,-1;-1,1]$ が入る。`moisture_conductance` は熱コンダクタンスと独立。分類名が異なっても、水分の基本伝達則は $K\Delta x$ である。

**標準住宅の蓄湿**　材料側の絶対湿度を $y$ とする。 $K=C_m/\tau$、標準住宅は $\tau=3600$ s、未指定では $\tau=\Delta t$。

$$
\frac{C_m}{\Delta t}(y-y^n)=K(x-y),\qquad
\frac{dy}{dx}=\frac{\Delta t}{\tau+\Delta t},\qquad
\frac{d[K(x-y)]}{dx}=\frac{C_m}{\tau+\Delta t}.
$$

最後の式は材料行を消去した室側の有効係数。1時間刻みで $\tau=1$ 時間なら、材料の現在湿度は室の現在湿度と材料の前時刻湿度の平均になる。水分専用の材料には独立した温度行がない。

**相変化熱**　`latent_coupling_mode` が無効なら相変化熱の追加はない。`from_phase_change` の顕熱方式では材料に蒸発・凝縮の潜熱を与える。湿り空気方式で空気・材料の両温度を扱う有効な相変化枝では、空気から材料への移動を正にとると

$$
r=K(x_a-x_m),\quad Q=r h_v(T_{\rm donor}),\quad
dQ=K h_v(T_{\rm donor})(dx_a-dx_m)+1846r\,dT_{\rm donor}.
$$

熱残差は空気側 $+Q$、材料側 $-Q$。水分専用材料のエンタルピー処理とは区別する。

**室内凝縮・表面結露**　室内凝縮は $r\ge0,\ x_{\rm sat}(T)-x\ge0,\ r[x_{\rm sat}(T)-x]=0$。適用対象の表面結露は $T_s>0$ ℃で $r=(UA_c/1006)\max(0,x-x_{\rm sat}(T_s))$。濡れ側の感度は $(UA_c/1006)(dx-x'_{\rm sat}dT_s)$、乾き側はゼロ。水分除去と凝縮熱を整合させる補正を行う。これは凝縮量の応答を説明する式で、全表面に独立の凝縮量列が常駐するという意味ではない。

## 6　空調・熱交換換気の行

### 6.1　発停・設定維持・能力上限

運転モードを固定し、暖房を $\sigma=+1$、冷房を $\sigma=-1$、処理量の大きさを $Q\ge0$ とする。温度優先の基本的な相補条件は $e=\sigma(T_r-T_{\rm set})$ に対して次のように読める。

|選択状態|理想化した条件|行列での扱い|
|---|---|---|
|停止|$Q=0,\ e\ge0$|設定維持の拘束を外す。停止・送風の境界で収支を解く|
|設定維持|$`0<Q<Q_{\max},\ e=0`$|室の熱収支を残し、コイル側の行を $T_r-T_{\rm set}=0$ に置換。室温列に1|
|上限|$Q=Q_{\max},\ e\le0$|適用対象ダクトでは設定温度行を $Q-Q_{\max}=0$ に置換。室温未達を許す|

表は単一モードのMCPの読み方。実装では発停保持、再起動帯、送風試算、能力や除湿の再評価もある。個別機すべてに $Q,s$ の2列を追加する構造ではない。運転機の吹出温度自体も $T$ の一部である。

### 6.2　可変速ダクトの追加2行

温度優先の適用可能な単一ダクトで負荷 $Q$ [W] と速度比 $s$ を追加する。縮約PTXの設定維持時には $D$ が顕熱、能力上限時には全熱になる。以下は吹出－吸込の符号付き処理熱。

```math
D_s=m[1006+1846(x_i+x_o)/2](T_o-T_i),\qquad
D_h=m(h_o-h_i).
```

$$
R_Q=Q-\sigma D,\qquad
R_s=Q_{\rm rated}s-\mathrm{clip}(Q,Q_{\min},Q_{\rm rated}).
$$

$$
dR_Q=dQ-\sigma\,dD,\quad dD_h=(h_o-h_i)dm+m(dh_o-dh_i),\qquad
dR_s=Q_{\rm rated}ds-\chi\,dQ .
$$

$\chi=1$ は指令の線形域、上下限と折点では0。 $dD_s$ は流量、温度差、平均湿度による比熱の3項を微分する。ファン枝の $m_s$ が空気・熱・水分の各行にも戻る。PTの設定維持時には実体積風量を用いる別の顕熱指令を使う。固定速度候補では速度比を独立に解かない。

### 6.3　冷房コイルの除湿

吹出絶対湿度を $x_o=F(T_i,T_o,x_i,m)$ と表せば、境界残差は $x_o-F$、その微分は

$$
dx_o-F_{T_i}dT_i-F_{T_o}dT_o-F_{x_i}dx_i-F_m dm .
$$

- 乾きコイルでは $x_o=x_i$。吸込湿度の係数は1。
- `rh95` は吹出温度と95%RHの湿度関係、`bf` は風量補正したバイパス率とコイル表面状態、`coil_aoaf` は風量依存の伝達率とコイル表面状態を使う。各方式で有効な制約を選んだ後、その分岐を微分する。
- 飽和上限が有効なら $dx_o=x'_{\rm sat}(T_o)dT_o$。除湿量の微分は $(x_i-x_o)dm+m(dx_i-dx_o)$。同じ吹出感度が全熱の微分にも入る。

湿度優先の風量候補の比較、過冷却下限の探索、発停の選択は外側の制御である。候補を固定した内部求解と、候補そのものの離散的な選択を区別する。COPや消費電力も一律にNewton未知数になるわけではない。

### 6.4　熱交換換気

給気側の基本式は $T_{SA}=(1-f)T_{OA}+fT_{RA}$、 $f=\eta\min(m_{SA},m_{EA})/m_{SA}$。出口行に

$$
dR=dT_{SA}-(1-f)dT_{OA}-f dT_{RA}-(T_{RA}-T_{OA})df
$$

を入れる。流量依存の $df$ が圧力列を作る。排気側は役割を交換する。湿度交換や凝縮が有効なら水分境界・飽和感度も扱う。濃度は別系統であり、PTXに濃度列はない。

## 7　枝の寄与は縮約後どこへ行くか

### 壁体温度の消去

残す節点を $r$、壁体内部を $w$ とすると、熱行列の縮約は

$$
K_{\rm red}=K_{rr}-K_{rw}K_{ww}^{-1}K_{wr},\qquad
b_{\rm red}=b_r-K_{rw}K_{ww}^{-1}b_w .
$$

例えば室と外気の間に、コンダクタンス $G_1,G_2$、熱容量 $C_w$ の壁節点が一つあると、室の対角への寄与は $G_1-G_1^2/(G_1+G_2+C_w/\Delta t)$。定常では直列合成になる。人体放射を受ける表面の室温列が変化すると縮約後の室温列も変わる。壁体ブロック自体が同じなら、その分解と単位応答を再利用できる。

### 水分の消去

壁体消去後、残す変数を $y=(P,T,A)$ とする。水分収支を各候補で満たしたとき、

$$
J_{XX} S=-J_{Xy},\qquad S=\frac{\partial X}{\partial y},\qquad
J_{\rm red}=J_{yy}+J_{yX}S .
$$

実装では逆行列を作らず、複数の右辺を解く。湿度依存密度で水分応答が $X=F(y,X)$ の形になる場合は $(I-F_X)S=F_y$ で戻りを含める。例えば人体発湿による室温列は、直接の熱源微分に加えて $J_{TX}S_T$ を通じて熱収支に戻る。冷房コイルでは同様に $J_{AX}S_T$ が負荷行に入る。

水分残差がまだゼロでない一般のブロック消去では、右辺にも $-R_y+J_{yX}J_{XX}^{-1}R_X$ の補正が要る。水分を先に解いた候補での全微分と区別する。

### 適用範囲と実装上の確認点

- 顕熱方式で湿度からの戻りがない場合はPTを先に解く。湿り空気方式や湿度依存密度で適用条件を満たす場合は縮約PTXを試す。顕熱方式でも冷房能力評価には潜熱が関係する。
- 縮約PTXの候補には温度・湿度の緩和、機器構成、未知数上限などの条件がある。v2.8.2では縮約後の圧力・温度の合計と水分の未知数がそれぞれ64以下。すべての時間帯が同じ行列で解かれるわけではない。
- 採用前に元の節点収支を検査する。候補が成立しなければ適用可能な固定速度候補や逐次法を使う。流向反転、乾湿切替、上下限での微分検証には、同じ分岐内での片側差分を使う。
- [数値微分による検証記録](../records/branch_ptx_audit.md)に、検査した運転状態、誤差、未検証範囲を示す。

## 8　実装を追う順序

|確認する箇所|v2.8.2 ソース・技術文書|
|---|---|
|入力と枝の種類|[validate_common.py](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/engine/app/builder/validate_common.py)・[flow_law.h](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/engine/solver/core/ventilation/flow_law.h)|
|流量式、密度|[flow_curve.h](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/engine/solver/core/ventilation/flow_curve.h)・[mass_flow.h](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/engine/solver/core/ventilation/mass_flow.h)|
|圧力行、輸送微分|[coupled_balance.h](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/engine/solver/core/coupled_balance.h)・[moist_transport_jacobian.h](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/engine/solver/core/thermal/moist_transport_jacobian.h)|
|熱枝と壁体|[coupled_assembly.h](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/engine/solver/core/coupled_assembly.h)・[thermal_edge_physics.h](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/engine/solver/core/thermal/thermal_edge_physics.h)・[thermal_schur.h](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/engine/solver/core/thermal/thermal_schur.h)|
|人体・水分|[people.h](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/engine/solver/core/people.h)・[coupled_water_response.h](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/engine/solver/core/coupled_water_response.h)・[material_phase.h](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/engine/solver/core/humidity/material_phase.h)|
|機器と湿度境界|[coupled_duct.h](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/engine/solver/core/coupled_duct.h)・[reduced_coil_water.h](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/engine/solver/core/humidity/reduced_coil_water.h)・[coupled_recovery.h](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/engine/solver/core/coupled_recovery.h)|
|組立・解法|[coupled_solver.cpp](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/engine/solver/core/coupled_solver.cpp) の `branchFlow`、`applyControlRows`、`addTransport`、`assembleDuty`、`evaluate`・[coupled_newton.h](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/engine/solver/core/coupled_newton.h)|
|導出・適用条件|[PTX行列](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/docs/math/03_ptx.md)・[連成](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/docs/specification/06_coupling.md)・[換気](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/docs/specification/07_ventilation.md)・[熱](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/docs/specification/08_thermal.md)・[水分](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/docs/specification/09_moisture.md)・[空調](https://github.com/iguchi-lab/vtsimnx/blob/v2.8.2/docs/specification/11_equipment.md)|
