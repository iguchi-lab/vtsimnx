from pathlib import Path
import json, textwrap, hashlib
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[3]
SNAP=json.loads((Path(__file__).parent/'source_references.json').read_text())
PATH=ROOT/'tutorials/math_solver/03_gauss_newton_lm.ipynb'
cells=[]
def md(s):cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(s).strip()))
def code(s):cells.append(nbf.v4.new_code_cell(textwrap.dedent(s).strip()))

md(r'''
# Gauss–Newton法・LM法：最小二乗・QR・減衰・圧力の基準

[数理・ソルバー編](https://github.com/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/README.md) ｜ [数学解説：Gauss–Newton法とLM法](https://github.com/iguchi-lab/vtsimnx/blob/main/docs/math/02_gauss_newton_lm.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/03_gauss_newton_lm.ipynb)

**大学院生向け／講義40分＋演習90分／2026年12月27日（日本時間）**

残差の最小二乗から更新式を導き、QR分解で実装します。二室の換気回路でGauss–Newton（GN）法とLevenberg–Marquardt（LM）法を比較し、減衰・特異な回路・物理収支を学びます。

1. ColabのCPUランタイムで「すべてのセルを実行」。vtsimNX本体・engine・APIキー・外部データは不要。
2. §2の圧力・開口・初期値、§5の減衰を変えて再実行する。
3. 反復表の更新量・残差・予想減少・実際の減少・採否と、各グラフを見比べる。

数学解説の§1〜§5と§9が主な対応範囲です。固定密度・受動開口の回路と数学的な例を扱います。ファン、浮力の密度連成、混合形式、風圧継続、製品の最後の減衰なし仕上げは移植しません。製品ソルバーの置換や速度評価ではありません。
''')
code(r'''
import sys, platform, json
from dataclasses import dataclass
import numpy as np
import pandas as pd
import scipy
from scipy.linalg import qr, solve_triangular
import matplotlib
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

plt.rcParams.update({'figure.dpi':110,'axes.grid':True,'axes.unicode_minus':False})
pd.set_option('display.precision',10)
pd.set_option('display.max_rows',120)
pd.set_option('display.max_columns',30)
FLOW_TOL=1e-11        # [m3/s] 教材での物理残差目標
GRAD_TOL=1e-12        # 列尺度で割った勾配の教材用停止目標
MAX_TRIALS=100        # QRを解く最大回数。LMの棄却も1回と数える。
SCALE_FLOOR=1e-14     # Jの列ノルムの下限。参照実装と同じ値。
LAMBDA_MIN=1e-16
LAMBDA_MAX=1e12
print('Python',sys.version.split()[0],'NumPy',np.__version__,'SciPy',scipy.__version__)
print('pandas',pd.__version__,'Matplotlib',matplotlib.__version__,platform.platform())
''')

md(r'''
## 1. 接続行列から残差とJacobianを作る

高圧側→第1室→第2室→低圧側の三つの開口を考えます。未知圧の室に関する接続行列は、枝が出る側を+1、入る側を−1として

$$B=\begin{bmatrix}-1&1&0\\0&-1&1\end{bmatrix},\quad
z=B^\mathsf{T}p+c,\quad c=\begin{bmatrix}P_H\\0\\-P_L\end{bmatrix}.$$

枝の向きに対して符号付きの風量を

$$q_e(z_e)=\operatorname{sign}(z_e)K_e\sqrt{|z_e|},\quad K_e=A_e\sqrt{2/\rho_a}$$

とします。$\rho_a$ は固定空気密度です。逆流は $q_e<0$ となり、接続行列を変える必要はありません。外からの固定流入を $b$ とすると

$$r=-Bq+b,\qquad D=\operatorname{diag}(\partial q_e/\partial z_e),\qquad
\boxed{J=-BDB^\mathsf{T}}.$$

単位は圧力Pa、風量m³/s、$J$ はm³/(s Pa)です。$D_e>0$ かつ固定圧側につながるこの回路では $-J$ が正定値になり、室圧が一意に決まります。

### 微小圧力差の直線化

開口の微分は原点で発散するため、数学解説と同じく $|z|<\varepsilon_p$ を直線でつなぎます。

$$q(z)=\begin{cases}Kz/\sqrt{\varepsilon_p}&|z|<\varepsilon_p\\
\operatorname{sign}(z)K\sqrt{|z|}&|z|\ge\varepsilon_p,
\end{cases}$$
$$q'(z)=\begin{cases}K/\sqrt{\varepsilon_p}&|z|<\varepsilon_p\\K/(2\sqrt{|z|})&|z|\ge\varepsilon_p.
\end{cases}$$

流量は連続ですが継ぎ目の傾きは跳びます。有限差分による微分の照合は、継ぎ目から離れて行います。既定 $\varepsilon_p=10^{-10}$ Paを両解法で共通にし、収束のために途中で変更しません。
''')
code(r'''
def opening(z,K,eps):
    z,K=np.broadcast_arrays(np.asarray(z,float),np.asarray(K,float))
    if eps<=0 or not np.isfinite(eps) or np.any(K<=0) or not np.isfinite(K).all():
        raise ValueError('epsとKは有限で正にしてください。')
    q=np.empty_like(z);d=np.empty_like(z)
    core=np.abs(z)<eps
    q[core]=K[core]*z[core]/np.sqrt(eps);d[core]=K[core]/np.sqrt(eps)
    q[~core]=np.sign(z[~core])*K[~core]*np.sqrt(np.abs(z[~core]))
    d[~core]=K[~core]/(2*np.sqrt(np.abs(z[~core])))
    return q,d

@dataclass
class Problem:
    fun: object
    jac: object
    exact: object
    data: dict
    name: str

def pressure_problem(high=3.,low=0.,areas=(.02,.02,.02),rho_a=1.2,eps=1e-10):
    areas=np.asarray(areas,float)
    if (areas.shape!=(3,) or not np.isfinite(np.r_[high,low,areas,rho_a,eps]).all()
        or high<=low or np.any(areas<=0) or rho_a<=0 or eps<=0):
        raise ValueError('圧力、正の開口3個、密度、切替圧力を確認してください。')
    K=areas*np.sqrt(2/rho_a)
    B=np.array([[-1.,1.,0.],[0.,-1.,1.]])
    c=np.array([high,0.,-low])
    def fun(p):return -B@opening(B.T@p+c,K,eps)[0]
    def jac(p):
        d=opening(B.T@p+c,K,eps)[1]
        return -(B*d)@B.T
    Q=np.sqrt((high-low)/np.sum(K**-2))
    exact=np.array([high-(Q/K[0])**2,low+(Q/K[2])**2])
    return Problem(fun,jac,exact,dict(B=B,c=c,K=K,eps=eps,high=high,low=low,
                                     gauge=False,floating=False), 'two-room pressure')

t=np.linspace(-2,2,1001);q,d=opening(t*1e-10,np.ones_like(t),1e-10)
fig,axs=plt.subplots(1,2,figsize=(10,3.5))
axs[0].plot(t,q/1e-5);axs[0].set(ylabel='q / (K sqrt(eps))',title='Continuous flow')
axs[1].plot(t,d*1e-5);axs[1].set(ylabel="q_prime / (K / sqrt(eps))",title='Jump in derivative')
for ax in axs:
    ax.set_xlabel('Pressure difference z / eps');ax.axvline(-1,color='gray',ls=':');ax.axvline(1,color='gray',ls=':')
plt.tight_layout();plt.show()
''')

md(r'''
## 2. 二室回路のパラメータ

既定条件は前のNewton教材と同じです。共通風量から独立な基準解を求められます。

$$Q^*=\sqrt{\frac{P_H-P_L}{K_H^{-2}+K_{12}^{-2}+K_L^{-2}}},\quad
p_1^*=P_H-(Q^*/K_H)^2,\quad p_2^*=P_L+(Q^*/K_L)^2.$$

この解析式は、各枝の解の圧力差が直線化領域の外にある場合の式です。既定条件と後の検証ではその条件を確認します。Newton更新やLM更新の計算に解析解は使いません。
''')
code(r'''
P_HIGH=3.0          # @param {type:"number"}
P_LOW=0.0          # @param {type:"number"}
AREA_H=0.02        # @param {type:"number"}
AREA_12=0.02       # @param {type:"number"}
AREA_L=0.02        # @param {type:"number"}
RHO_A=1.2          # @param {type:"number"}
EPS_P=1e-10        # @param {type:"number"}
INITIAL_P1=2.0     # @param {type:"number"}
INITIAL_P2=1.5     # @param {type:"number"}

physical=pressure_problem(P_HIGH,P_LOW,(AREA_H,AREA_12,AREA_L),RHO_A,EPS_P)
initial=np.array([INITIAL_P1,INITIAL_P2])
if not np.isfinite(initial).all():raise ValueError('初期圧力は有限値にしてください。')
print('接続行列 B =\n',physical.data['B'])
print('初期の枝圧力差 [Pa] =',physical.data['B'].T@initial+physical.data['c'])
print('初期残差 [m3/s] =',physical.fun(initial))
display(pd.DataFrame(physical.jac(initial),index=['r1','r2'],columns=['p1','p2']))
print('解析解 [Pa] =',physical.exact)
print('解析式の適用条件：',np.all(np.abs(physical.data['B'].T@physical.exact+physical.data['c'])>EPS_P))
''')

md(r'''
## 3. 最小二乗からGauss–Newton法を導く

未知数 $n$ 個、残差 $m\ge n$ 個について

$$f(p)=\frac12\|r(p)\|_2^2,\quad r(p+\Delta p)\approx r+J\Delta p$$

とし、線形化した残差の二乗和を最小化します。

$$\min_{\Delta p}\frac12\|r+J\Delta p\|_2^2.$$

更新量で微分して0とすると

$$\boxed{J^\mathsf{T}J\Delta p=-J^\mathsf{T}r}.$$

正方・正則ならNewton法と同じ方向です。また

$$\nabla f=J^\mathsf{T}r,\quad
\nabla^2f=J^\mathsf{T}J+\sum_i r_i\nabla^2r_i$$

なので、GN法はHessianの後半を省いた近似とも読めます。滑らかなゼロ残差解では省いた項が消え、Newton法と同様の速い局所収束を期待できます。非ゼロ残差の最小点では同じ議論はできません。

### QR分解で解く

正規方程式を直接作ると、厳密算術では $\kappa_2(J^\mathsf{T}J)=\kappa_2(J)^2$。浮動小数点では小さな方向を失うことがあります。ここでは列ピボット付きQRを使います。

$$JP=Q_1R,\quad Rv=-Q_1^\mathsf{T}r,\quad\Delta p=Pv.$$

$m>n$ のとき、$r$ の $Q_1$ に直交する成分は更新量で消せず、最小残差として残ります。**最小二乗の停留と、物理残差が0になることは別**です。

GN方向の方向微分は $g=r^\mathsf{T}J\Delta p=-\|J\Delta p\|^2\le0$。教材ではArmijo条件 $f(p+\alpha\Delta p)\le f(p)+10^{-4}\alpha g$ を使い、$\alpha$ を半減します。
''')
code(r'''
def qr_solve(A,b):
    A=np.asarray(A,float);b=np.asarray(b,float)
    if A.ndim!=2 or A.shape[0]<A.shape[1] or b.shape!=(A.shape[0],):
        raise ValueError('m>=nの最小二乗行列と対応する右辺が必要です。')
    if not np.isfinite(A).all() or not np.isfinite(b).all():raise ValueError('nonfinite linear system')
    Q,R,piv=qr(A,mode='economic',pivoting=True)
    diag=np.abs(np.diag(R));limit=np.finfo(float).eps*max(A.shape)*(diag.max() if diag.size else 0.)
    rank=int(np.count_nonzero(diag>limit))
    if rank<A.shape[1]:raise np.linalg.LinAlgError('rank-deficient QR')
    v=solve_triangular(R,-Q.T@(-b))
    answer=np.empty(A.shape[1]);answer[piv]=v
    return answer,rank

def gn_step(J,r):return qr_solve(J,-r)[0]

# 正方ならNewton方向と一致する。
J=physical.jac(initial);r=physical.fun(initial)
print('GN方向 [Pa] =',gn_step(J,r))
print('Newton方向との差 [Pa] =',np.max(np.abs(gn_step(J,r)-np.linalg.solve(J,-r))))
assert np.allclose(gn_step(J,r),np.linalg.solve(J,-r),rtol=1e-12,atol=1e-12)

# 条件の悪い例。正規方程式は比較実験のここだけで作る。
eta=1e-8
A=np.array([[1.,1.],[1.,1.+eta],[1.,1.-eta]])
known=np.array([1.,-1.]);rhs=A@known
xqr,_=qr_solve(A,rhs)
try:
    xnormal=np.linalg.solve(A.T@A,A.T@rhs)
    normal_error=np.max(np.abs(xnormal-known));normal_status='computed'
except np.linalg.LinAlgError:
    normal_error=np.nan;normal_status='singular after forming A.T A'
display(pd.DataFrame([{'method':'pivoted QR','error':np.max(np.abs(xqr-known)),'status':'computed'},
                      {'method':'normal equations','error':normal_error,'status':normal_status}]))
print('cond(A) =',np.linalg.cond(A),'cond(A.T A) =',np.linalg.cond(A.T@A))
assert np.max(np.abs(xqr-known))<1e-6
''')

md(r'''
## 4. LM法：更新量への罰則と拡大QR

遠くへ進みすぎないように、更新量に罰則を加えます。

$$\min_{\Delta p}\frac12\|r+J\Delta p\|^2+\frac{\lambda}{2}\|S\Delta p\|^2,$$
$$\boxed{(J^\mathsf{T}J+\lambda S^2)\Delta p=-J^\mathsf{T}r}.$$

$S=\operatorname{diag}(s_j)$ は列の尺度です。基本は $s_j=\|J_{:,j}\|_2$。参照実装に合わせて下限 $10^{-14}$ を設けます。$\lambda$ は無次元で、$S\Delta p$ は残差と同じ単位です。

$\hat J=JS^{-1}$、$\delta=S\Delta p$ とすると

$$\boxed{\min_\delta\left\|\begin{bmatrix}\hat J\\\sqrt\lambda I\end{bmatrix}\delta+
\begin{bmatrix}r\\0\end{bmatrix}\right\|^2},\quad\Delta p=S^{-1}\delta.$$

ここでも正規方程式を作らず、縦に継いだ行列をQRで解きます。

- $\lambda\to0$：GN方向へ近づく。
- 大きな $\lambda$：$\Delta p\approx-\lambda^{-1}S^{-2}J^\mathsf{T}r$。**列尺度をそろえた座標での**最急降下に近づく。
- $\lambda>0$ かつ全 $s_j>0$：正則化した係数行列は正定値。ただし元の回路の圧力が一意になったことを意味しない。

直線探索は方向を保って長さを変えます。LMは一般に方向も変えます。1変数のときだけ、$S=|J|$（下限が働かない場合）から $\Delta p=(1+\lambda)^{-1}(-r/J)$ と単純化できます。
''')
code(r'''
def column_scales(J):return np.maximum(np.linalg.norm(J,axis=0),SCALE_FLOOR)

def lm_step(J,r,lam):
    if not np.isfinite(lam) or lam<0:raise ValueError('lambdaは有限で0以上です。')
    s=column_scales(J);n=J.shape[1]
    A=np.vstack((J/s,np.sqrt(lam)*np.eye(n)))
    b=-np.r_[r,np.zeros(n)]
    delta,_=qr_solve(A,b)
    return delta/s

# 数学解説の sign(p)*sqrt(|p|)、p=1 の1更新を再現。
r0=np.array([1.]);J0=np.array([[.5]]);source_rows=[]
for lam in [0.,1.,10.]:
    step=lm_step(J0,r0,lam);p=1.+step[0]
    fnext=.5*abs(p)
    js=J0@step;pred=float(-r0@js-.5*js@js);actual=.5-fnext
    source_rows.append({'lambda':lam,'new p':p,'actual reduction':actual,
                        'predicted reduction':pred,'gain rho':actual/pred})
display(pd.DataFrame(source_rows))
assert abs(source_rows[1]['new p'])<1e-14
assert abs(source_rows[1]['gain rho']-4/3)<1e-12
assert abs(source_rows[2]['new p']-9/11)<1e-12

# 更新方向の違いを、Rosenbrock型の数学的な残差で見る。
rosen=Problem(lambda x:np.array([10*(x[1]-x[0]**2),1-x[0]]),
              lambda x:np.array([[-20*x[0],10.],[-1.,0.]]),np.array([1.,1.]),{},'Rosenbrock residual')
rose_initial=np.array([-1.2,1.])
Jr,rr=rosen.jac(rose_initial),rosen.fun(rose_initial)
directions=[]
fig,ax=plt.subplots(figsize=(6,4.5))
for lam in [0.,.01,.1,1.,10.]:
    dp=lm_step(Jr,rr,lam);end=rose_initial+dp
    directions.append({'lambda':lam,'delta1':dp[0],'delta2':dp[1],
                        'trial f':.5*np.dot(rosen.fun(end),rosen.fun(end))})
    ax.annotate('',xy=end,xytext=rose_initial,arrowprops={'arrowstyle':'->'})
    ax.scatter(*end,s=25);ax.annotate(f'lambda={lam:g}',end,xytext=(3,3),textcoords='offset points',fontsize=8)
ax.scatter(*rose_initial,c='black',label='start');ax.scatter(1,1,c='red',marker='x',label='root')
ax.set(xlabel='x1',ylabel='x2',title='LM changes direction as well as length')
ax.legend();plt.tight_layout();plt.show()
display(pd.DataFrame(directions))
''')

md(r'''
## 5. 減衰を予想と実際の減少で調整する

減少の予想には、罰則を含めない線形化残差を使います。

$$\operatorname{pred}=f(p)-\frac12\|r+J\Delta p\|^2
=-r^\mathsf{T}J\Delta p-\frac12\|J\Delta p\|^2,$$
$$\operatorname{ared}=f(p)-f(p+\Delta p),\qquad\rho_g=\operatorname{ared}/\operatorname{pred}.$$

$\rho_g$ は減少の比であり、空気密度 $\rho_a$ と別です。試行で丸められた実際の更新量から予想を評価します。

| 状況 | 教材のLM更新 |
|---|---|
| 開始 | $\lambda=10^{-4}$（変更可） |
| $\rho_g>0.75$ | 採用、$\lambda\leftarrow\max(10^{-16},\lambda/4)$ |
| $0.25\le\rho_g\le0.75$ | 採用、減衰は維持 |
| $10^{-4}<\rho_g<0.25$ | 採用、減衰を2倍 |
| $\rho_g\le10^{-4}$、減少なし、非有限の試行 | 棄却、圧力を保持し減衰を10倍 |

GNはArmijo直線探索、LMはこの採否規則で比較します。1回はQRを1回解く試行で、LMの棄却も回数に含めます。採用回数と残差評価回数も別に表示します。

**停止の意味**：`target='root'` は残差最大値で合否を決めます。`target='least_squares'` は列尺度で割った勾配の小ささでも停止できますが、物理収支の合格を意味しません。停滞・非有限・階数不足・上限到達は失敗として返します。製品の精度再試行と最後の減衰なし仕上げは、教材には含めません。
''')
code(r'''
INITIAL_LAMBDA=1e-4  # @param {type:"number"}

def solve(pr,start,method='gn',target='root',tol=FLOW_TOL,grad_tol=GRAD_TOL,
          lam0=INITIAL_LAMBDA,max_trials=MAX_TRIALS,armijo=True,trace=True):
    if method not in ('gn','lm') or target not in ('root','least_squares'):
        raise ValueError('methodまたはtargetが不正です。')
    x=np.atleast_1d(np.array(start,float)).copy()
    if (not np.isfinite(x).all() or not np.isfinite([tol,grad_tol,lam0]).all()
        or tol<=0 or grad_tol<=0 or lam0<=0 or max_trials<0):
        raise ValueError('初期値・許容値・減衰・上限を確認してください。')
    lam=float(lam0);history=[];trials=[];line_trials=[]
    evaluations=0;accepted_updates=0;factors=0;stagnant=0
    def evaluate(y):
        nonlocal evaluations
        evaluations+=1
        with np.errstate(over='ignore',invalid='ignore'):
            return np.atleast_1d(np.asarray(pr.fun(y),float))
    def finish(ok,reason):
        return dict(x=x.copy(),converged=ok,reason=reason,qr_trials=factors,
                    accepted_updates=accepted_updates,residual_evaluations=evaluations,
                    history=history,trials=pd.DataFrame(trials),line_trials=pd.DataFrame(line_trials),
                    method=method,target=target)
    for attempt in range(max_trials+1):
        r=evaluate(x)
        if not np.isfinite(r).all() or r.size<x.size:return finish(False,'invalid residual')
        f=float(.5*r@r);norm=float(np.linalg.norm(r,np.inf))
        if trace and (not history or history[-1]['updates']!=accepted_updates):
            history.append(dict(trial=attempt,updates=accepted_updates,x=x.copy(),r_inf=norm,f=f))
        if norm<=tol:return finish(True,'root residual accepted')
        J=np.asarray(pr.jac(x),float)
        if J.shape!=(r.size,x.size) or not np.isfinite(J).all():return finish(False,'invalid Jacobian')
        s=column_scales(J);scaled_gradient=float(np.linalg.norm((J.T@r)/s,np.inf))
        if scaled_gradient<=grad_tol:
            return finish(target=='least_squares',
                          'least-squares stationary' if target=='least_squares' else 'stationary nonzero residual')
        if attempt==max_trials:return finish(False,'iteration limit')
        try:step=gn_step(J,r) if method=='gn' else lm_step(J,r,lam)
        except (np.linalg.LinAlgError,ValueError):return finish(False,'QR rank or solve failure')
        factors+=1
        if not np.isfinite(step).all():return finish(False,'nonfinite step')
        base=x.copy();base_lam=lam;alpha=1.;accepted=False
        pred=np.nan;actual=np.nan;gain=np.nan;candidate=x.copy();candidate_f=np.nan
        if method=='gn':
            slope=float(r@(J@step))
            if armijo and slope>=0:return finish(False,'non-descent direction')
            for half in range(31 if armijo else 1):
                alpha=2.**(-half);candidate=base+alpha*step
                rr=evaluate(candidate)
                if rr.shape==r.shape and np.isfinite(rr).all():
                    candidate_f=float(.5*rr@rr)
                    accepted=not armijo or candidate_f<=f+1e-4*alpha*slope
                if trace:line_trials.append(dict(trial=attempt,alpha=alpha,f_trial=candidate_f,
                                                 Armijo_limit=f+1e-4*alpha*slope,accepted=accepted))
                if accepted:break
            reason='accepted' if accepted else 'Armijo exhausted'
        else:
            candidate=base+step
            actual_step=candidate-base
            if np.all(actual_step==0):return finish(False,'rounded step')
            js=J@actual_step;pred=float(-r@js-.5*js@js)
            rr=evaluate(candidate)
            if rr.shape==r.shape and np.isfinite(rr).all():
                candidate_f=float(.5*rr@rr);actual=f-candidate_f
                gain=actual/pred if pred>0 else -np.inf
                accepted=bool(pred>0 and gain>1e-4 and actual>0)
            reason='accepted' if accepted else 'rejected; keep base pressure'
            if accepted:
                if gain>.75:lam=max(LAMBDA_MIN,lam*.25)
                elif gain<.25:lam*=2
            else:lam*=10
        used_step=candidate-base
        if trace:
            row=dict(trial=attempt,updates_before=accepted_updates,f=f,r_inf=norm,
                     scaled_gradient=scaled_gradient,lam=base_lam if method=='lm' else 0.,
                     alpha=alpha,predicted=pred,actual=actual,gain=gain,f_trial=candidate_f,
                     accepted=accepted,lambda_next=lam if method=='lm' else 0.,reason=reason,
                     rank_J=int(np.linalg.matrix_rank(J)))
            for j in range(x.size):row.update({f'x{j+1}':base[j],f'delta{j+1}':used_step[j],f'trial_x{j+1}':candidate[j]})
            trials.append(row)
        if accepted:
            x=candidate;accepted_updates+=1
            stagnant=stagnant+1 if f-candidate_f<=f*1e-12 else 0
            if stagnant>=3:return finish(False,'stagnation')
        elif method=='gn':return finish(False,'Armijo exhausted')
        if method=='lm' and lam>LAMBDA_MAX:return finish(False,'damping limit')
    raise RuntimeError('unreachable')

def state_table(result,exact=None):
    rows=[]
    for h in result['history']:
        row={k:h[k] for k in ('trial','updates','r_inf','f')}
        for j,v in enumerate(h['x']):row[f'x{j+1}']=v
        if exact is not None:row['error_inf']=float(np.linalg.norm(h['x']-exact,np.inf))
        rows.append(row)
    return pd.DataFrame(rows)

def flow_audit(pr,result):
    d=pr.data;p=result['x']
    z=d['B'].T@p+d['c'];Q=opening(z,d['K'],d['eps'])[0]
    if d['floating']:
        balance=np.array([d['supply'][0]-Q[0],d['supply'][1]+Q[0]])
    else:balance=np.array([Q[0]-Q[1],Q[1]-Q[2]])
    physical_error=float(np.max(np.abs(balance)))
    gauge_error=abs(p[0]-d['reference']) if d['gauge'] else 0.
    unique=np.linalg.matrix_rank(pr.jac(p))==p.size
    return dict(flow_balanced=physical_error<=FLOW_TOL,pressure_unique=bool(unique),
                flow_error=physical_error,gauge_error=float(gauge_error),
                pressure_error=(float(np.max(np.abs(p-pr.exact))) if pr.exact is not None else np.nan),
                accepted=bool(result['converged'] and physical_error<=FLOW_TOL
                              and gauge_error<1e-8 and unique))

pair_results={m:solve(physical,initial,m) for m in ('gn','lm')}
for method,res in pair_results.items():
    print(method,res['reason'],'QR',res['qr_trials'],'採用',res['accepted_updates'])
    display(state_table(res,physical.exact));display(res['trials'])
    print('元の枝流量による独立検査：',flow_audit(physical,res))
    assert flow_audit(physical,res)['accepted']
''')

md(r'''
## 6. 二室回路と非線形な数学例で比較する

二室の既定条件では、解析解は $(2,1)$ Paです。滑らかなゼロ残差解の近傍ではGNと弱い減衰のLMが近い動きを示します。採用点の履歴は、試行番号と採用更新数の両方を記録しています。

次に $r(x)=[10(x_2-x_1^2),\;1-x_1]^\mathsf{T}$ を初期点 $(-1.2,1)$ から解きます。これは換気の回路ではなく、曲がった谷での手法の違いを見る数学的な例です。解は $(1,1)$。GNはArmijoによる歩幅、LMは予想と実際の比による減衰で進みます。

GNとLMで、QR試行回数・採用回数・残差評価数を分けてください。回数だけで製品の計算速度の優劣を決めることはできません。
''')
code(r'''
def comparison_plot(pr,results,label,pressure=True):
    fig,axs=plt.subplots(1,3,figsize=(13,3.7))
    for method,res in results.items():
        t=state_table(res,pr.exact)
        axs[0].semilogy(t['trial'],np.maximum(t.r_inf,1e-15),'o-',label=method)
        axs[1].semilogy(t['updates'],np.maximum(t.error_inf,1e-15),'o-',label=method)
        for j in range(len(pr.exact)):
            axs[2].plot(t['updates'],t[f'x{j+1}'],'o-',label=f'{method} x{j+1}')
    axs[0].set(xlabel='QR trials',ylabel='Residual infinity norm',title='Residual at accepted states')
    axs[1].set(xlabel='Accepted updates',ylabel='Error to exact solution',title='Error convergence')
    axs[2].set(xlabel='Accepted updates',ylabel='Pressure [Pa]' if pressure else 'Mathematical variable',title='Unknowns')
    for ax in axs:ax.legend(fontsize=7)
    fig.suptitle(label);fig.tight_layout();plt.show()

comparison_plot(physical,pair_results,'Two-room fixed-density pressure')
rose_results={m:solve(rosen,rose_initial,m,tol=1e-10,grad_tol=1e-14) for m in ('gn','lm')}
for method,res in rose_results.items():
    print(method,res['converged'],res['reason'],'QR',res['qr_trials'],
          '採用',res['accepted_updates'],'残差評価',res['residual_evaluations'])
    assert res['converged'] and np.max(np.abs(res['x']-rosen.exact))<1e-8
comparison_plot(rosen,rose_results,'Nonlinear least-squares mathematical example',pressure=False)

gx=np.linspace(-1.7,1.5,180);gy=np.linspace(-.8,2.,180);X,Y=np.meshgrid(gx,gy)
F=.5*(100*(Y-X*X)**2+(1-X)**2)
fig,ax=plt.subplots(figsize=(6,4.5))
im=ax.contourf(X,Y,np.log10(np.maximum(F,1e-6)),levels=25)
fig.colorbar(im,ax=ax,label='log10 f (mathematical example)')
for method,res in rose_results.items():
    xy=np.array([h['x'] for h in res['history']]);ax.plot(xy[:,0],xy[:,1],'o-',ms=3,label=method)
ax.scatter(1,1,c='red',marker='x',s=70,label='root');ax.set(xlabel='x1',ylabel='x2',title='Accepted trajectories')
ax.legend();plt.tight_layout();plt.show()
''')

md(r'''
## 7. LMの棄却と減衰の履歴を読む

LMの表は**棄却も含む全試行**です。棄却した行の次でも現在点が同じで、減衰だけが増えていることを確認してください。モデルの予想が合えば減衰を弱めます。比のグラフは負の値も描ける対称対数軸を使います。

一定の減衰を残すと収束が遅くなることも、1変数の線形残差 $r(x)=x-a$ で確認します。

$$e_{k+1}=\frac{\lambda}{1+\lambda}e_k.$$

$\lambda=0$ なら1更新、$\lambda=1$ なら誤差が半分ずつ、$\lambda=10$ なら10/11倍ずつです。大きな減衰を保ったままでは速い局所収束を期待できません。
''')
code(r'''
lm_trace=rose_results['lm']['trials']
display(lm_trace)
assert (~lm_trace.accepted).any()
fig,axs=plt.subplots(1,2,figsize=(11,3.6))
axs[0].semilogy(lm_trace.trial,lm_trace.lam,'o-')
rejected=lm_trace[~lm_trace.accepted]
axs[0].scatter(rejected.trial,rejected.lam,c='red',marker='x',label='rejected')
axs[0].set(xlabel='QR trial',ylabel='lambda',title='Adaptive damping');axs[0].legend()
axs[1].plot(lm_trace.trial,lm_trace.gain,'o-')
for v in [1e-4,.25,.75]:axs[1].axhline(v,color='gray',ls=':')
axs[1].set_yscale('symlog',linthresh=.1)
axs[1].set(xlabel='QR trial',ylabel='actual / predicted reduction',title='Gain ratio including rejections')
plt.tight_layout();plt.show()

linear_errors={}
for lam in [0.,1.,10.]:
    x=np.array([2.]);errors=[abs(x[0])]
    for k in range(12):
        x=x+lm_step(np.ones((1,1)),x,lam);errors.append(abs(x[0]))
    linear_errors[lam]=np.array(errors)
    if lam>0:assert np.allclose(np.array(errors[1:])/errors[:-1],lam/(1+lam))
fig,ax=plt.subplots(figsize=(6,3.5))
for lam,e in linear_errors.items():ax.semilogy(np.arange(len(e)),np.maximum(e,1e-15),'o-',label=f'fixed lambda={lam:g}')
ax.set(xlabel='Accepted updates',ylabel='Error (display floor 1e-15)',title='Why damping must decrease near a root')
ax.legend();plt.tight_layout();plt.show()
''')

md(r'''
## 8. 圧力の基準がない回路とゲージ

二室の間に開口が1本だけあり、固定流入が $b=(q_f,-q_f)$ と釣り合う回路です。

$$B=\begin{bmatrix}1\\-1\end{bmatrix},\quad
r=\begin{bmatrix}q_f-q(p_1-p_2)\\q(p_1-p_2)-q_f\end{bmatrix},\quad
J=\begin{bmatrix}-d&d\\d&-d\end{bmatrix}.$$

$J(1,1)^\mathsf{T}=0$。流量で決まるのは圧力差だけで、共通の圧力を足しても残差は変わりません。LMの正則化で更新量を求められても、この物理的な不定性は残ります。

基準圧を $p_1=p_a$ とするゲージ行を追加します。教材では単位をそろえるため

$$r_g=w_g(p_1-p_a),\qquad w_g=0.03\ \mathrm{m^3/(s\,Pa)}$$

とします。ゲージと流量収支を同時に0にできれば、重みは流量解に影響しません。物理判定では**元の室の流量収支と、圧力単位のゲージ誤差を別々に確認**します。

固定流入の総和が0でなければ、全室の流量収支を同時に満たせません。ゲージや減衰でその不整合を修復することはできません。
''')
code(r'''
def floating_problem(supply=(.01,-.01),gauge=False,reference=0.,weight=.03):
    K=np.array([.02*np.sqrt(2/1.2)]);B=np.array([[1.],[-1.]])
    b=np.asarray(supply,float);eps=1e-10
    if b.shape!=(2,) or not np.isfinite(b).all() or weight<=0 or not np.isfinite([reference,weight]).all():
        raise ValueError('流入・ゲージを確認してください。')
    def fun(x):
        r=-B@opening(B.T@x,K,eps)[0]+b
        return np.r_[r,weight*(x[0]-reference)] if gauge else r
    def jac(x):
        d=opening(B.T@x,K,eps)[1];J=-(B*d)@B.T
        return np.vstack((J,[weight,0.])) if gauge else J
    exact=None
    if gauge and abs(b.sum())<1e-15:
        dp=np.sign(b[0])*(abs(b[0])/K[0])**2
        exact=np.array([reference,reference-dp])
    return Problem(fun,jac,exact,dict(B=B,c=np.zeros(1),K=K,eps=eps,supply=b,
                                     gauge=gauge,reference=reference,floating=True),'floating two-room')

free=floating_problem();gauged=floating_problem(gauge=True)
free_gn=solve(free,[1.,-1.],'gn')
free_lm=solve(free,[1.,-1.],'lm')
shift_lm=solve(free,[101.,99.],'lm')
gauge_gn=solve(gauged,[1.,-1.],'gn')
gauge_lm=solve(gauged,[1.,-1.],'lm')
gauge_rows=[]
for label,pr,res in [('free GN',free,free_gn),('free LM',free,free_lm),
                     ('free LM +100 Pa',free,shift_lm),('gauge GN',gauged,gauge_gn),('gauge LM',gauged,gauge_lm)]:
    a=flow_audit(pr,res)
    gauge_rows.append({'case':label,'residual_converged':res['converged'],'reason':res['reason'],
                       'p1':res['x'][0],'p2':res['x'][1],'mean p':np.mean(res['x']),**a})
display(pd.DataFrame(gauge_rows))
assert not free_gn['converged'] and free_gn['reason']=='QR rank or solve failure'
assert free_lm['converged'] and shift_lm['converged']
assert np.allclose(shift_lm['x']-free_lm['x'],100.,atol=1e-8)
assert not flow_audit(free,free_lm)['pressure_unique']
assert flow_audit(gauged,gauge_gn)['accepted'] and flow_audit(gauged,gauge_lm)['accepted']

bad_mass=floating_problem(supply=(.01,-.008),gauge=True)
inconsistent=solve(bad_mass,[1.,-1.],'lm',target='least_squares',grad_tol=1e-10)
print('流入不整合の最小二乗停止：',inconsistent['converged'],inconsistent['reason'])
print('元の物理合否：',flow_audit(bad_mass,inconsistent))
assert inconsistent['converged'] and not flow_audit(bad_mass,inconsistent)['flow_balanced']
assert flow_audit(bad_mass,inconsistent)['flow_error']>=.001-1e-9
''')

md(r'''
## 9. 最小二乗の停留点と物理的な根を区別する

数学解説の、矛盾する二つの式 $r(x)=(x-1,x-3)^\mathsf{T}$ です。$f=(x-2)^2+1$ なので最小点は2ですが、最小値は1で、残差は0になりません。GNとLMで最小点へ進めても、「二つの条件を満たした」とは言えません。

圧力誤差についても同様です。$\delta p\approx J^{-1}\delta r$ なので、残差だけで圧力誤差の大きさは決まりません。弱い隙間、ゲージの有無、Jacobianの尺度を併せて確認します。許容値を緩めて未収束を成功にしないことが基本です。
''')
code(r'''
conflict=Problem(lambda x:np.array([x[0]-1,x[0]-3]),lambda x:np.ones((2,1)),
                 np.array([2.]),{},'inconsistent mathematical equations')
ls_results={m:solve(conflict,[0.],m,target='least_squares') for m in ('gn','lm')}
rows=[]
for m,res in ls_results.items():
    rr=conflict.fun(res['x'])
    rows.append({'method':m,'x':res['x'][0],'stopped':res['converged'],'reason':res['reason'],
                 'f':.5*rr@rr,'max residual':np.linalg.norm(rr,np.inf)})
    assert res['converged'] and abs(res['x'][0]-2)<1e-8 and np.linalg.norm(rr,np.inf)>.99
root_conflict=solve(conflict,[0.],'gn',target='root')
assert not root_conflict['converged'] and root_conflict['reason']=='stationary nonzero residual'
display(pd.DataFrame(rows))
xx=np.linspace(-.3,4,200)
fig,ax=plt.subplots(figsize=(6,3.5));ax.plot(xx,(xx-2)**2+1,label='f(x)')
for m,res in ls_results.items():
    t=state_table(res,conflict.exact);ax.plot(t.x1,t.f,'o-',label=m)
ax.axhline(0,color='gray',ls=':');ax.set(xlabel='x',ylabel='f',title='A minimum can retain nonzero residual')
ax.legend();plt.tight_layout();plt.show()
''')

md(r'''
## 10. 導出・数値解法・物理収支を実行検証する

中心差分、独立解析解、QRと正規方程式の代数的一致を別々に確認します。正規方程式との照合は条件のよい小行列に限定し、実際の反復ではQRだけを使います。乱数は固定します。

二室の60条件を両手法で解きます。初期値には枝の向きと逆の流れが生じるものも含みます。枝の登録方向を反転しても、物理残差とJacobianが変わらないことも検証します。予想と実際の減少は非正規化の同じ二乗和で評価し、棄却時の状態保持も確認します。
''')
code(r'''
def central_J(pr,x,h=1e-6):
    return np.column_stack([(pr.fun(x+h*np.eye(len(x))[j])-pr.fun(x-h*np.eye(len(x))[j]))/(2*h)
                            for j in range(len(x))])

rng=np.random.default_rng(20261227);algebra_errors=[]
for k in range(20):
    A=rng.normal(size=(5,2));rr=rng.normal(size=5)
    for lam in [0.,1e-4,1.,10.]:
        s=column_scales(A)
        direct=np.linalg.solve(A.T@A+lam*np.diag(s*s),-A.T@rr)
        err=np.max(np.abs(lm_step(A,rr,lam)-direct));algebra_errors.append(float(err))
        assert err<2e-12

default=pressure_problem();p=np.array([2.,1.5]);J=default.jac(p);r=default.fun(p)
assert np.max(np.abs(J-central_J(default,p)))<1e-8
assert np.max(np.abs(lm_step(J,r,1e-12)-gn_step(J,r)))<1e-10
large=lm_step(J,r,1e6)
descent=-(J.T@r)/(column_scales(J)**2*1e6)
assert np.linalg.norm(large-descent)/np.linalg.norm(descent)<1e-5

# 向きを反転した枝はB,c,qが一緒に反転し、残差とJは同じ。
flip=np.array([-1.,1.,-1.]);B=default.data['B']*flip;c=default.data['c']*flip
q,d=opening(B.T@p+c,default.data['K'],default.data['eps'])
assert np.allclose(-B@q,default.fun(p),rtol=1e-13,atol=1e-14)
assert np.allclose(-(B*d)@B.T,J,rtol=1e-13,atol=1e-14)

# 原点近傍の線形区間は、枝の流量だけで微分を照合する。
eps=1e-10;z=np.array([-.25,.0,.25])*eps;h=eps/16
q,d=opening(z,np.ones(3),eps)
fd=(opening(z+h,np.ones(3),eps)[0]-opening(z-h,np.ones(3),eps)[0])/(2*h)
assert np.allclose(fd,d,rtol=1e-13)

checks=[]
for case in range(60):
    low=rng.uniform(-3,1);high=low+rng.uniform(.5,8)
    areas=rng.uniform(.007,.045,3);density=rng.uniform(1.05,1.3)
    pr=pressure_problem(high,low,areas,density)
    start=low+rng.uniform(-.3,1.3,2)*(high-low)
    assert np.min(np.abs(pr.data['B'].T@pr.exact+pr.data['c']))>pr.data['eps']
    # 継ぎ目から十分離れた状態で中心差分を使う。
    if np.min(np.abs(pr.data['B'].T@start+pr.data['c']))>1e-3:
        je=float(np.max(np.abs(central_J(pr,start)-pr.jac(start))))
        assert je<2e-7
    else:je=np.nan
    for method in ('gn','lm'):
        result=solve(pr,start,method)
        a=flow_audit(pr,result)
        assert a['accepted'],(case,method,result['reason'])
        assert a['pressure_error']<1e-7
        checks.append({'case':case,'method':method,'qr_trials':result['qr_trials'],
                       'accepted_updates':result['accepted_updates'],'J_error':je,**a})
validation=pd.DataFrame(checks)
display(validation.groupby('method')[['qr_trials','accepted_updates','flow_error','pressure_error','J_error']].max())

# LMで棄却された試行の次の現在点は、棄却前と一致する。
for i in range(len(lm_trace)-1):
    if not lm_trace.iloc[i].accepted:
        assert np.array_equal(lm_trace.iloc[i][['x1','x2']].to_numpy(),
                              lm_trace.iloc[i+1][['x1','x2']].to_numpy())
for result in [*pair_results.values(),*rose_results.values()]:
    t=state_table(result)
    assert np.all(np.diff(t.f)<=0)

assert not solve(default,p,'gn',max_trials=0)['converged']
invalid=Problem(lambda x:np.array([np.nan,np.nan]),default.jac,None,{},'invalid')
assert solve(invalid,p,'lm')['reason']=='invalid residual'
for kwargs in [dict(areas=(0,.02,.02)),dict(rho_a=0),dict(eps=0),dict(high=0,low=1)]:
    try:pressure_problem(**kwargs)
    except ValueError:pass
    else:raise AssertionError('invalid physical input accepted')

VALIDATION_SUMMARY=dict(pressure_cases=60,pressure_solves=len(checks),
    max_pressure_error_Pa=float(validation.pressure_error.max()),
    max_flow_balance_m3s=float(validation.flow_error.max()),
    max_jacobian_difference=float(validation.J_error.max()),
    max_augmented_QR_algebra_error=float(max(algebra_errors)),
    gain_table_rows=len(source_rows),
    Rosenbrock_GN_QR_trials=rose_results['gn']['qr_trials'],
    Rosenbrock_LM_QR_trials=rose_results['lm']['qr_trials'],
    Rosenbrock_LM_rejections=int((~lm_trace.accepted).sum()),
    ungauged_GN_failure=free_gn['reason'],
    unbalanced_flow_correctly_rejected=not flow_audit(bad_mass,inconsistent)['flow_balanced'])
print(json.dumps(VALIDATION_SUMMARY,indent=2,ensure_ascii=False))
print('導出・反復・物理収支・失敗処理の検証に合格しました。')
''')

md(r'''
## 11. 演習と確認の目安

1. $r=-Bq$ から $J=-BDB^\mathsf{T}$ を導き、二室の非対角項の符号を説明する。枝の向きを反転しても物理残差が同じになる理由を示す。
2. GNの正規方程式を更新量で微分して導く。正方・正則な場合にNewton方向と同じになることを示す。
3. 拡大QRの二乗ノルムを展開し、$\lambda\|S\Delta p\|^2$ の罰則と一致することを示す。
4. $r=\operatorname{sign}(p)\sqrt{|p|}$、$p=1$、$\lambda=0,1,10$ の表を手計算する。$\lambda=1$ の予想減少0.375と実減少0.5から比4/3を得る。
5. LMの履歴で棄却された行を一つ選ぶ。現在点が保持され、減衰だけが10倍になっているか確認する。
6. 固定減衰の線形例で、誤差の比が $\lambda/(1+\lambda)$ になることを導く。解の近くで減衰を弱める意味を説明する。
7. 圧力基準のない回路に全室+100 Paを与える。流量は同じでも圧力が異なることと、LM正則化の役割を区別する。
8. 固定流入が0.01と−0.008 m³/sのとき、流量収支残差の最大値が少なくとも0.001 m³/sになる理由を、全室の和から説明する。

**確認**：$\lambda>0$ で正則化行列が正定値になるためには $S$ が正の対角を持つことが必要です。零感度列を下限で扱っても、元の物理問題に情報が増えたことにはなりません。最小二乗の停留、流量収支の合否、圧力の一意性を分けて判断します。

### 前後の教材

[Newton法教材](https://github.com/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/02_newton.ipynb)では接線とArmijo条件を、[二室MCP教材](https://github.com/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/01_two_room_mcp.ipynb)では折れ目でのJacobianを学べます。次の[PTX行列の数学解説](https://github.com/iguchi-lab/vtsimnx/blob/main/docs/math/03_ptx.md)では、単位の異なる収支を含む同時求解へ進みます。
''')

provenance={'repository_base_commit':SNAP['base'],'sources':[]}
for p in ['docs/math/02_gauss_newton_lm.md','engine/solver/core/ventilation/pressure_newton.cpp']:
    v=SNAP['files'][p]
    provenance['sources'].append({'path':p,'blob_sha':v['sha'],
                                 'sha256_text':v['sha256_text']})
md('''## 12. 出典と実行検証の記録

数学解説のGauss–Newton法・LM法の章と、取得時点の圧力求解実装を参照しました。以下に基準コミットと取得本文のハッシュを記録します。列尺度の下限と主要な減衰規則も実装で照合しています。

全コードセルを新規PythonプロセスのIPythonで実行し、表と図を保存します。Colabサービス上のブラウザ実行は未実施です。条件数の例は環境により数値の見え方が変わるため、正規方程式が必ず同じエラーになることは前提にしません。QRの精度と物理基準解との照合を検証します。
''')
code('SOURCE_PROVENANCE = '+repr(provenance)+r'''

print(json.dumps(SOURCE_PROVENANCE,indent=2,ensure_ascii=False))
print(json.dumps(VALIDATION_SUMMARY,indent=2,ensure_ascii=False))
print('必須セルの実行が終了しました。')
''')
nb=nbf.v4.new_notebook(cells=cells,metadata={
    'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},
    'language_info':{'name':'python','version':'3.12'},
    'colab':{'name':'03_gauss_newton_lm.ipynb','provenance':[]},
    'vtsimnx_tutorial':{'created_jst':'2026-12-27','topic':'Gauss-Newton and LM','source':provenance}
})
nbf.validate(nb);PATH.parent.mkdir(parents=True,exist_ok=True);nbf.write(nb,PATH)
print(PATH,'cells',len(cells),'code',sum(c.cell_type=='code' for c in cells))
