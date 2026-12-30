# 数理・ソルバー編

[チュートリアル全体](../README.md) ｜ [数値解法の数学](../../docs/math/README.md)

大学院生向けに、ソルバーの計算原理を小さな回路で導出し、Pythonで実行して確かめるチュートリアルです。「数学解説を読む → 数値と図で確認する → vtsimNXのモデル計算へ進む」という順で学びます。

## 教材

第0章〜第7章に対応する基礎教材8本と、結露MCPと枝別行列の発展教材2本を収録します。第1〜4章を順に学ぶ場合は教材02（Newton法）→03（Gauss–Newton法・LM法）→04（PTX行列）→01（MCP）の順に進みます。

| 番号 | 教材 | 学ぶこと | Colab |
|---|---|---|---|
| 00 | [数学の準備](00_basics.ipynb) | 開口流量の一次近似、二室の熱収支、固有値と条件数を調べる | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/00_basics.ipynb) |
| 01 | [二室の熱回路で学ぶ空調MCP](01_two_room_mcp.ipynb) | 温度感度行列と射影残差のJacobianを導き、半平滑Newton法と座標更新法の各反復・熱流・熱収支・計算時間を比べる | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/01_two_room_mcp.ipynb) |
| 02 | [Newton法：接線・Jacobian・直線探索・収束性](02_newton.ipynb) | 一室・二室の流量収支から更新式を導き、接線・2次収束・Armijo条件・初期値と失敗例を数値と図で確認する | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/02_newton.ipynb) |
| 03 | [Gauss–Newton法・LM法：最小二乗・QR・減衰・圧力の基準](03_gauss_newton_lm.ipynb) | 接続行列から残差とJacobianを導き、QR・減衰・試行の採否・ゲージ・最小二乗と物理合否を比較する | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/03_gauss_newton_lm.ipynb) |
| 04 | [PTX行列](04_ptx.ipynb) | 一室の温度差換気でNewton法と逐次法を比較し、壁温・絶対湿度の消去を検算する | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/04_ptx.ipynb) |
| 05 | [線形方程式](05_linear_algebra.ipynb) | 熱・湿気の行列を組み立て、分解・縮約・応答と反復収束を検算する | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/05_linear_algebra.ipynb) |
| 06 | [反復法と一次元の求根](06_fixed_point.ipynb) | 緩和と収束予測、室圧の求根、ファンの周期的な往復を調べる | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/06_fixed_point.ipynb) |
| 07 | [時間積分](07_time_integration.ipynb) | 後退Euler法の刻み幅と精度、濃度の行列指数とKrylov法を比較する | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/07_time_integration.ipynb) |
| 08 | [熱・水分連成と結露MCP](08_condensation_coupling_mcp.ipynb) | 全熱回路の結露感度、縮約Jacobian、複数結露面と乾湿境界、解析微分・独立収支を検証する | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/08_condensation_coupling_mcp.ipynb) |
| 09 | [枝から組み立てるNewton行列](09_branch_matrix.ipynb) | 換気5枝と熱2枝から縮約・空調MCPまでを8段階で検査 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/09_branch_matrix.ipynb) |

教材01は外気温・室間熱コンダクタンス・暖冷房能力、教材02は外気側圧力・開口面積・密度・初期室圧、教材03はそれらとLMの初期減衰、教材04は発熱と初期温度、教材05は室間熱コンダクタンス、教材06は初期温度と緩和係数を変更できます。パラメータセルの編集で条件を変えられます。教材01は任意のスライダー操作にも対応しています。表・図・実行検証結果を保存しているので、再計算前にも内容を読めます。

## 対応する数学解説

### 教材00：数学の準備

[第0章](../../docs/math/00_basics.md)に対応します。開口流量の一次近似、二室の熱収支、固有値と条件数を調べる実験です。

### 教材01：二室MCP

| 章 | 教材01で確認する内容 |
|---|---|
| [Newton法](../../docs/math/01_newton.md) | 残差・Jacobian・連立更新・残差減少の線探索（教材 §3〜§5） |
| [混合相補性問題（MCP）](../../docs/math/04_complementarity.md) | 停止・部分負荷・能力上限の射影、折れ目で選ぶJacobian、二つの解法（教材 §3〜§8） |
| [線形方程式](../../docs/math/05_linear_algebra.md) | 二室の保存式から温度感度行列を求め、同じLU分解で右辺を取り替えて解く（教材 §1〜§2） |
| [反復法と一次元の求根](../../docs/math/06_fixed_point.md) | 座標更新の一巡ごとの縮小率と、室間結合が強い場合の未収束（教材 §8） |

### 教材02：Newton法

数学解説の[Newton法](../../docs/math/01_newton.md)の§1〜§6に対応します。接線の導出、一室の更新履歴、二室のJacobian、2次収束の誤差係数、直線探索、重根・特異系・非滑らかな例を学びます。数学解説が共通係数を省いた二室例は、実風量と規格化風量の両方を表示して照合します。

### 教材03：Gauss–Newton法・LM法

数学解説の[Gauss–Newton法とLM法](../../docs/math/02_gauss_newton_lm.md)の§1〜§5と§9に対応します。接続行列と枝流量から残差・Jacobianを組み立て、最小二乗・正規方程式を導き、実際にはQRで解きます。二室回路と数学例でGNのArmijo直線探索とLMの減衰を比較し、全試行の予想減少・実減少・採否を記録します。ゲージ、非ゼロ残差の最小点、不整合な流量収支も扱います。

各教材の末尾には、手計算・パラメータ変更・収支や収束性の演習があります。vtsimNXの入力作成とAPI実行は、[操作・モデル構築編](../README.md#model-building)の熱回路・空調の教材へ進んでください。

### 教材04：PTX行列

[第3章](../../docs/math/03_ptx.md)の§1〜5に対応します。後半では顕熱と湿り空気の行列を比較し、縮約後に壁温と絶対湿度を復元します。

### 教材05：線形方程式

[第5章](../../docs/math/05_linear_algebra.md)の§1〜7に対応します。直接法の解を基準に、Jacobi法の収束率と条件数の影響を確かめます。

### 教材06：反復法と一次元の求根

[第6章](../../docs/math/06_fixed_point.md)の§1〜5に対応します。温度差換気の反復と室圧の求根を追い、収束する振動と周期的な往復を比較します。

### 教材07：時間積分

[第7章](../../docs/math/07_time_integration.md)に対応します。後退Euler法の刻み幅と精度、濃度の行列指数とKrylov法を比較する実験です。

### 教材08：熱・水分連成と結露MCP

[PTX行列](../../docs/math/03_ptx.md)、[混合相補性問題](../../docs/math/04_complementarity.md)、[線形方程式](../../docs/math/05_linear_algebra.md)を横断する発展教材です。[Issue #910の結露感度の提案](https://github.com/iguchi-lab/vtsimnx/issues/910#issuecomment-8115769911)を基に、二節点の局所応答0.2042 Kと全回路応答0.6682 Kから、温度依存潜熱、複数面の結露、乾湿境界、射影型Newton法へ進みます。物性は教材用近似であり、製品のPTXや物性式の移植ではありません。

### 教材09　枝別の残差とヤコビアン

[一室演習](../../docs/principles/room_workshop.md)の後に、段階1〜4で各枝の寄与と合計を読み、段階5〜7で湿度・壁温を消去する前後を比較します。段階8では冷房能力を変え、設定維持と上限でどの行が変わるか確認します。

## 実行方法

ColabのCPUランタイムで「すべてのセルを実行」してください。**vtsimNX本体、engine、APIキー、気象ファイル、Driveのマウントは不要**です。科学計算にはNumPy、SciPy、pandas、Matplotlib、IPythonを使います。スライダー用のipywidgetsがなくても、パラメータセルの編集で同じ実験ができます。

ローカルではPython 3.10以上とJupyterを用意し、必要なパッケージを導入してノートを開きます。

```bash
python -m pip install numpy scipy pandas matplotlib ipython ipywidgets jupyterlab
python -m jupyterlab
```

## 検証と適用範囲

2026年12月27日（日本時間）、Google Colabのブラウザ画面で基礎教材00〜07の全8教材の「すべてのセルを実行」を行い、**72/72コードセル**が完了しました。数式の描画を確認し、主な表・グラフと計算値を照合しました。教材内で意図的に扱う未収束例や入力エラーは、セルの実行失敗には含めていません。

| 教材 | 完了セル数 | Python 3 ランタイム | 検証記録 |
|---|---:|---|---|
| [00　数学の準備](00_basics.ipynb) | 5/5 | CPU | [記録](00_basics_validation.json) |
| [01　二室MCP](01_two_room_mcp.ipynb) | 15/15 | CPU | [記録](01_two_room_mcp_validation.json) |
| [02　Newton法](02_newton.ipynb) | 12/12 | CPU | [記録](02_newton_validation.json) |
| [03　Gauss–Newton法・LM法](03_gauss_newton_lm.ipynb) | 12/12 | CPU | [記録](03_gauss_newton_lm_validation.json) |
| [04　PTX行列](04_ptx.ipynb) | 7/7 | CPU | [記録](04_ptx_validation.json) |
| [05　線形方程式](05_linear_algebra.ipynb) | 8/8 | CPU | [記録](05_linear_algebra_validation.json) |
| [06　反復法と一次元の求根](06_fixed_point.ipynb) | 7/7 | CPU | [記録](06_fixed_point_validation.json) |
| [07　時間積分](07_time_integration.ipynb) | 6/6 | T4 | [記録](07_time_integration_validation.json) |

教材07はCPUの割り当てができなかったため、無料枠のT4で実行しました。計算にはNumPy・SciPyを使い、GPUは不要です。後退Euler法で6時間後の室温は10.132622 ℃、刻み幅に対する観測次数は0.999413でした。

各JSONの `colab_validation` が今回の実行記録です。`executed_notebook_sha256` は実行時点のファイル、`notebook_sha256` は掲載版を指します。教材02・03は実行後に検証状況を記したMarkdownのみを更新しました。保存済みの出力と従来のPython検証値は維持しています。

### 教材00：数学の準備

2026年12月27日にPythonで全5コードセルを実行し、図3枚を保存しました。[検証記録](00_basics_validation.json)

### 教材01：二室MCP

- 2026年12月27日、日本時間。全15コードセルを新規PythonプロセスのIPythonで実行し、表と図を保存しました。
- 文書の外気0・10・24・35℃の4条件を両手法で確認しました。境界・強制OFF・禁止モード・初期値変更・乱数固定のパラメータ試験を含め、計336回の解法実行を独立解と照合しています。
- 追加条件の最大独立解との差は負荷約1.67×10⁻⁷ W、温度約8.71×10⁻¹⁰ K、最大独立熱収支残差は約2.14×10⁻¹² Wでした。
- 両解法の射影残差許容値は10⁻⁷ W、上限はNewton40更新／座標40巡です。室間1000 W/K・外気10℃の座標法は40巡で未収束となり、その失敗を明示します。自動的に反復上限を延長しません。
- 対象は固定コンダクタンス・定常・直接熱投入・理想顕熱能力の二室回路です。湿度、潜熱、可変風量、実機COP、最短運転停止時間を含みません。
- 計算時間は教材のPython実装の局所計時です。参照記録のC++実験や、製品・年間計算の速度との比較には使いません。

定式化と計測方針は[空調MCP参照実験](../../docs/records/hvac_mcp_reference_2026-12-25.md)に基づきます。

### 教材02：Newton法

- 2026年12月27日、日本時間。全12コードセルを新規PythonプロセスのIPythonで実行し、表と図を保存しました。
- 一室・二室の120条件を解析解・独立流量収支・差分Jacobianと照合しました。最大圧力差は約3.15×10⁻¹⁰ Pa、最大流量収支残差は約8.83×10⁻¹² m³/s、Jacobianと中心差分の最大差は約2.12×10⁻¹¹ m³/(s Pa)でした。
- 初期値と開口面積比の30条件を、全更新とArmijo直線探索で比較しました。全更新20/30、直線探索30/30が収束し、失敗理由も表示しています。
- 往復する全更新、特異なJacobian、残差非有限、定義域外、反復上限、線探索失敗を確認しました。これらを成功に読み替えません。
- 対象は固定密度・固定開口・定常の一室／二室回路と数学的な反例です。製品のGauss–Newton/LMやPTX経路の実行ではありません。直線探索による全条件での収束保証は主張しません。
- 実行検証の数値とノートブックのハッシュは[02_newton_validation.json](02_newton_validation.json)に保存しています。

### 教材03：Gauss–Newton法・LM法

- 2026年12月27日、日本時間。全12コードセルを新規PythonプロセスのIPythonで実行し、表と8枚の図を保存しました。
- 二室回路60条件をGN・LMの両方で解いた120実行を、解析解・独立流量収支・差分Jacobianと照合しました。最大圧力差は約3.84×10⁻¹⁰ Pa、最大流量収支残差は約5.88×10⁻¹² m³/s、Jacobianと中心差分の最大差は約2.98×10⁻¹⁰ m³/(s Pa)でした。
- 条件のよい小行列で拡大QRとLM正規方程式の代数的一致を照合し、最大差は約1.78×10⁻¹⁵でした。実際の反復では正規方程式を作りません。
- Rosenbrock型の数学例はGNがQR10回、LMがQR35回（棄却10回）で根に到達しました。LMが常に少ない回数で済むという主張ではありません。
- 非ゼロ最小点付近の減少量は残差差分の恒等式で安定に評価します。許容値は緩めていません。停留点への到達と物理的な根への収束を区別します。
- ゲージのない回路、全圧の共通シフト、不整合な固定流入、棄却時の状態保持、反復上限、不正入力も確認しました。対象は固定密度・受動開口と数学例で、製品の圧力求解経路の移植ではありません。
- 実行検証の数値・出典・ノートブックのハッシュは[03_gauss_newton_lm_validation.json](03_gauss_newton_lm_validation.json)に保存しています。

### 教材04：PTX行列

2026年12月27日にPythonで全7コードセルを実行し、図5枚を保存しました。発熱5条件×初期温度6条件×2解法を二分法と照合し、顕熱・湿り空気の縮約前後の反復を比較しました。[検証記録](04_ptx_validation.json)

### 教材05：線形方程式

2026年12月27日にPythonで全8コードセルを実行し、図5枚を保存しました。負荷21条件の応答と室間熱コンダクタンス6条件の反復を照合しました。[検証記録](05_linear_algebra_validation.json)

### 教材06：反復法と一次元の求根

2026年12月27日にPythonで全7コードセルを実行し、図5枚を保存しました。初期温度6条件×緩和係数5条件と、室圧の3解法を検証しました。[検証記録](06_fixed_point_validation.json)

### 教材07：時間積分

2026年12月27日にPythonで全6コードセルを実行し、図4枚を保存しました。[検証記録](07_time_integration_validation.json)

### 教材08：熱・水分連成と結露MCP

- 2026年12月27日（日本時間）、Pythonの同一プロセスIPythonカーネルで全14コードセルを実行し、表と図6枚を保存しました。Google Colabサービス上での実行確認は未実施です。
- 二節点の指定値、全系MCPとSchur補の補正、全列解析微分と数値微分、乾湿境界の左右微分を照合しました。
- 固定seedの100合成条件すべてで収束と熱・水分・相補性の独立収支を確認し、うち12条件では乾湿列挙解と全系MCPも比較しました。
- 全回路感度・局所感度・対角感度の比較は同じ物理式と停止許容値で行います。反復回数・小規模な計算時間から製品の高速化率は主張しません。
- [実行検証の数値・ハッシュ・適用範囲](08_condensation_coupling_mcp_validation.json)を参照してください。既存00〜07のColab検証記録はこの教材の実行確認を含みません。


### 教材09　枝別の残差とヤコビアン

[全8段階の実行条件と結果](../../docs/records/branch_matrix_lesson.md)を参照してください。ローカルIPythonでの検証です。
