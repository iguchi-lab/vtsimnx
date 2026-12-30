# vtsimnx チュートリアル

**どちらから始めるか**　建物の入力や出力を学ぶ場合は操作・モデル構築編、式の解き方を学ぶ場合は[一室演習](../docs/principles/room_workshop.md)と[数理・ソルバー編](math_solver/README.md)を使います。両編の番号は独立しています。

旧版vtsim・vtsimnxの計算例から代表的な18例を選び、vtsimnxの検証版で実行できる形に整理しました。同じ計算は統合し、換気・熱・湿気・空気質・空調の異なる計算方法を学べる構成にしています。各ノートには目的、入力、計算コード、検証時の表・図、発展課題があります。

操作・モデル構築編は、最初に [実行ガイド](00_%E5%AE%9F%E8%A1%8C%E3%82%AC%E3%82%A4%E3%83%89.ipynb) を開いてください。01〜17は計算入力をノート内に持ち、18の外部入力は同じフォルダの `house_annual_input.json.gz` です。

## 学ぶ目的から選ぶ

| 編 | 学ぶこと | 実行環境 |
|---|---|---|
| [操作・モデル構築編](#model-building) | vtsimnxの入力作成、モデル計算、結果の表示（既存の18教材） | 17を除きengineが必要 |
| [数理・ソルバー編](math_solver/README.md) | 保存式・感度行列・Jacobian・数値解法を小さな回路で学ぶ | 数学解説の全8章に対応。Pythonのみ、engine不要 |

<a name="教材一覧"></a>
<a name="model-building"></a>

## 操作・モデル構築編（18教材）

以下の18教材の表と図は v2.6.0 で計算した結果です。Colabで再計算する場合も、17以外は接続可能なengineが必要です。

| 番号 | 教材 | 主な計算 | Colab |
|---|---|---|---|
| 01 | [三節点の換気計算](01_%E4%B8%89%E7%AF%80%E7%82%B9%E3%81%AE%E6%8F%9B%E6%B0%97%E8%A8%88%E7%AE%97.ipynb) | 固定風量100 m³/hと2つの開口から、室内圧力と圧力損失を求める。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/01_%E4%B8%89%E7%AF%80%E7%82%B9%E3%81%AE%E6%8F%9B%E6%B0%97%E8%A8%88%E7%AE%97.ipynb) |
| 02 | [風圧と隙間](02_%E9%A2%A8%E5%9C%A7%E3%81%A8%E9%9A%99%E9%96%93.ipynb) | 風上・風下の風圧と隙間のべき乗則から流量・室内圧力を求める。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/02_%E9%A2%A8%E5%9C%A7%E3%81%A8%E9%9A%99%E9%96%93.ipynb) |
| 03 | [ファンのPQ特性](03_%E3%83%95%E3%82%A1%E3%83%B3%E3%81%AEPQ%E7%89%B9%E6%80%A7.ipynb) | ファンPQ特性と流路抵抗から運転点を求める。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/03_%E3%83%95%E3%82%A1%E3%83%B3%E3%81%AEPQ%E7%89%B9%E6%80%A7.ipynb) |
| 04 | [一室の発熱と蓄熱](04_%E4%B8%80%E5%AE%A4%E3%81%AE%E7%99%BA%E7%86%B1%E3%81%A8%E8%93%84%E7%86%B1.ipynb) | 発熱・換気・壁の熱損失と熱容量から室温の時間変化を求める。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/04_%E4%B8%80%E5%AE%A4%E3%81%AE%E7%99%BA%E7%86%B1%E3%81%A8%E8%93%84%E7%86%B1.ipynb) |
| 05 | [授業の9節点熱回路](05_%E6%8E%88%E6%A5%AD%E3%81%AE9%E7%AF%80%E7%82%B9%E7%86%B1%E5%9B%9E%E8%B7%AF.ipynb) | 4種類の壁を9節点の熱回路で表し、48時間の温度応答を求める。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/05_%E6%8E%88%E6%A5%AD%E3%81%AE9%E7%AF%80%E7%82%B9%E7%86%B1%E5%9B%9E%E8%B7%AF.ipynb) |
| 06 | [壁層・日射・夜間放射](06_%E5%A3%81%E5%B1%A4%E3%83%BB%E6%97%A5%E5%B0%84%E3%83%BB%E5%A4%9C%E9%96%93%E6%94%BE%E5%B0%84.ipynb) | 同じ日射・夜間放射の下で、RC壁の層順による室温差を比較する。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/06_%E5%A3%81%E5%B1%A4%E3%83%BB%E6%97%A5%E5%B0%84%E3%83%BB%E5%A4%9C%E9%96%93%E6%94%BE%E5%B0%84.ipynb) |
| 07 | [湿気容量と吸放湿](07_%E6%B9%BF%E6%B0%97%E5%AE%B9%E9%87%8F%E3%81%A8%E5%90%B8%E6%94%BE%E6%B9%BF.ipynb) | 湿気容量の有無による絶対湿度の応答を比較する。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/07_%E6%B9%BF%E6%B0%97%E5%AE%B9%E9%87%8F%E3%81%A8%E5%90%B8%E6%94%BE%E6%B9%BF.ipynb) |
| 08 | [CO2減衰と多室保存](08_CO2%E6%B8%9B%E8%A1%B0%E3%81%A8%E5%A4%9A%E5%AE%A4%E4%BF%9D%E5%AD%98.ipynb) | CO₂濃度の減衰と多室間の移流・保存を確認する。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/08_CO2%E6%B8%9B%E8%A1%B0%E3%81%A8%E5%A4%9A%E5%AE%A4%E4%BF%9D%E5%AD%98.ipynb) |
| 09 | [粉塵沈着とフィルター](09_%E7%B2%89%E5%A1%B5%E6%B2%88%E7%9D%80%E3%81%A8%E3%83%95%E3%82%A3%E3%83%AB%E3%82%BF%E3%83%BC.ipynb) | 粒子濃度に対する沈着とフィルターの影響を比較する。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/09_%E7%B2%89%E5%A1%B5%E6%B2%88%E7%9D%80%E3%81%A8%E3%83%95%E3%82%A3%E3%83%AB%E3%82%BF%E3%83%BC.ipynb) |
| 10 | [床下を介した多室暖房](10_%E5%BA%8A%E4%B8%8B%E3%82%92%E4%BB%8B%E3%81%97%E3%81%9F%E5%A4%9A%E5%AE%A4%E6%9A%96%E6%88%BF.ipynb) | 床下から各室への暖気分配と室温を求める縮約モデル。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/10_%E5%BA%8A%E4%B8%8B%E3%82%92%E4%BB%8B%E3%81%97%E3%81%9F%E5%A4%9A%E5%AE%A4%E6%9A%96%E6%88%BF.ipynb) |
| 11 | [顕熱交換と全熱交換](11_%E9%A1%95%E7%86%B1%E4%BA%A4%E6%8F%9B%E3%81%A8%E5%85%A8%E7%86%B1%E4%BA%A4%E6%8F%9B.ipynb) | 顕熱交換と全熱交換による給気温湿度を比較する。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/11_%E9%A1%95%E7%86%B1%E4%BA%A4%E6%8F%9B%E3%81%A8%E5%85%A8%E7%86%B1%E4%BA%A4%E6%8F%9B.ipynb) |
| 12 | [別室設置の空調制御](12_%E5%88%A5%E5%AE%A4%E8%A8%AD%E7%BD%AE%E3%81%AE%E7%A9%BA%E8%AA%BF%E5%88%B6%E5%BE%A1.ipynb) | 制御対象の室と空調の吸込・吹出節点を分けて計算する。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/12_%E5%88%A5%E5%AE%A4%E8%A8%AD%E7%BD%AE%E3%81%AE%E7%A9%BA%E8%AA%BF%E5%88%B6%E5%BE%A1.ipynb) |
| 13 | [温度優先・湿度優先・再熱](13_%E6%B8%A9%E5%BA%A6%E5%84%AA%E5%85%88%E3%83%BB%E6%B9%BF%E5%BA%A6%E5%84%AA%E5%85%88%E3%83%BB%E5%86%8D%E7%86%B1.ipynb) | 温度優先・湿度優先・再熱による室温湿度と負荷を比較する。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/13_%E6%B8%A9%E5%BA%A6%E5%84%AA%E5%85%88%E3%83%BB%E6%B9%BF%E5%BA%A6%E5%84%AA%E5%85%88%E3%83%BB%E5%86%8D%E7%86%B1.ipynb) |
| 14 | [潜熱モデル比較](14_%E6%BD%9C%E7%86%B1%E3%83%A2%E3%83%87%E3%83%AB%E6%AF%94%E8%BC%83.ipynb) | rh95・bf・coil_aoafによる潜熱処理の差を比較する。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/14_%E6%BD%9C%E7%86%B1%E3%83%A2%E3%83%87%E3%83%AB%E6%AF%94%E8%BC%83.ipynb) |
| 15 | [隙間倍率6条件の比較](15_%E9%9A%99%E9%96%93%E5%80%8D%E7%8E%876%E6%9D%A1%E4%BB%B6%E3%81%AE%E6%AF%94%E8%BC%83.ipynb) | 隙間倍率0、0.5、1、2、4、8の換気量を比較する。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/15_%E9%9A%99%E9%96%93%E5%80%8D%E7%8E%876%E6%9D%A1%E4%BB%B6%E3%81%AE%E6%AF%94%E8%BC%83.ipynb) |
| 16 | [枚方のαA推定モデル](16_%E6%9E%9A%E6%96%B9%E3%81%AE%CE%B1A%E6%8E%A8%E5%AE%9A%E3%83%A2%E3%83%87%E3%83%AB.ipynb) | 14節点・20流路の初期開口モデルで目標風量との差を確認する。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/16_%E6%9E%9A%E6%96%B9%E3%81%AE%CE%B1A%E6%8E%A8%E5%AE%9A%E3%83%A2%E3%83%87%E3%83%AB.ipynb) |
| 17 | [実測と気象の前処理](17_%E5%AE%9F%E6%B8%AC%E3%81%A8%E6%B0%97%E8%B1%A1%E3%81%AE%E5%89%8D%E5%87%A6%E7%90%86.ipynb) | 合成データで時刻・欠測・集計・湿り空気の物性変換を確認する。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/17_%E5%AE%9F%E6%B8%AC%E3%81%A8%E6%B0%97%E8%B1%A1%E3%81%AE%E5%89%8D%E5%87%A6%E7%90%86.ipynb) |
| 18 | [全館空調の保存入力を再計算](18_%E5%85%A8%E9%A4%A8%E7%A9%BA%E8%AA%BF%E3%81%AE%E4%BF%9D%E5%AD%98%E5%85%A5%E5%8A%9B%E3%82%92%E5%86%8D%E8%A8%88%E7%AE%97.ipynb) | 保存済み年間入力から冬・夏の各24時間を切り出して全館空調を計算する。 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/18_%E5%85%A8%E9%A4%A8%E7%A9%BA%E8%AA%BF%E3%81%AE%E4%BF%9D%E5%AD%98%E5%85%A5%E5%8A%9B%E3%82%92%E5%86%8D%E8%A8%88%E7%AE%97.ipynb) |

## 数理・ソルバー編

2026年12月27日にGoogle Colabで基礎教材00〜07の全8教材・72コードセルの実行を確認しました。[実行環境と教材別の検証記録](math_solver/README.md#検証と適用範囲)

[数理・ソルバー編の目次](math_solver/README.md)では、数学解説と対応させて計算原理を学びます。現在の教材はvtsimNX本体やengineを使わず、ColabのCPUランタイムで実行できます。

| 番号 | 教材 | 内容 | Colab |
|---|---|---|---|
| 数理00 | [数学の準備](math_solver/00_basics.ipynb) | 開口流量の一次近似、二室の熱収支、固有値と条件数を調べる | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/00_basics.ipynb) |
| 数理01 | [二室の熱回路で学ぶ空調MCP](math_solver/01_two_room_mcp.ipynb) | 温度感度行列・射影Jacobianの導出、半平滑Newton法と座標更新法の各反復・熱流・熱収支・計算時間の比較 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/01_two_room_mcp.ipynb) |
| 数理02 | [Newton法：接線・Jacobian・直線探索・収束性](math_solver/02_newton.ipynb) | 一室・二室の圧力計算、各反復・2次収束・初期値・失敗例を数値と図で確認 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/02_newton.ipynb) |
| 数理03 | [Gauss–Newton法・LM法](math_solver/03_gauss_newton_lm.ipynb) | 最小二乗・QR・減衰の導出、反復と採否、圧力ゲージ、物理合否の比較 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/03_gauss_newton_lm.ipynb) |
| 数理04 | [PTX行列](math_solver/04_ptx.ipynb) | 一室の温度差換気でNewton法と逐次法を比較し、壁温・絶対湿度の消去を検算する | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/04_ptx.ipynb) |
| 数理05 | [線形方程式](math_solver/05_linear_algebra.ipynb) | 熱・湿気の行列を組み立て、分解・縮約・応答と反復収束を検算する | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/05_linear_algebra.ipynb) |
| 数理06 | [反復法と一次元の求根](math_solver/06_fixed_point.ipynb) | 緩和と収束予測、室圧の求根、ファンの周期的な往復を調べる | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/06_fixed_point.ipynb) |
| 数理07 | [時間積分](math_solver/07_time_integration.ipynb) | 後退Euler法の刻み幅と精度、濃度の行列指数とKrylov法を比較する | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/07_time_integration.ipynb) |
| 数理08 | [熱・水分連成と結露MCP](math_solver/08_condensation_coupling_mcp.ipynb) | 全熱回路の結露感度、縮約Jacobian、複数結露面と乾湿境界、解析微分・独立収支を検証する | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/08_condensation_coupling_mcp.ipynb) |
| 数理09 | [枝から組み立てるNewton行列](math_solver/09_branch_matrix.ipynb) | 換気5枝と熱2枝から縮約・空調MCPまでを8段階で検査 | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/math_solver/09_branch_matrix.ipynb) |

数理00では基準圧、数理01では外気温・室間コンダクタンス・暖冷房能力、数理02では外気側圧力・開口面積・密度・初期値、数理03ではそれらとLMの初期減衰、数理04では発熱と初期温度、数理05では室間熱コンダクタンス、数理06では初期温度と緩和係数、数理07では時間刻みと時定数の比を変更できます。[数学解説の目次](../docs/math/README.md)で各章と教材の対応を確認できます。依存パッケージと独立した実行検証の範囲は、[専用の案内](math_solver/README.md#検証と適用範囲)にまとめています。

## 標準住宅のノート

18教材とは別に、標準住宅（`vt.standard_house`）を使うノートが2本あります。どちらもColab用で、結果は同梱していません。

| ノート | 内容 | 必要なもの | Colab |
|---|---|---|---|
| [基礎断熱住宅の等級と隙間倍率](standard_house_foundation.ipynb) | 等級4〜7と隙間倍率0〜8を組み合わせ、自然室温または全館空調で年間計算する | HASP気象ファイル、風圧係数CSV、engine | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/standard_house_foundation.ipynb) |
| [標準住宅の外皮性能](standard_house_envelope_rating.ipynb) | 面積と層構成からUA・ηAC・ηAHを計算する | なし（気象・engine不要） | [開く](https://colab.research.google.com/github/iguchi-lab/vtsimnx/blob/main/tutorials/standard_house_envelope_rating.ipynb) |

個別空調と全館空調の年間計算をスクリプトで行う場合は、[標準住宅の計算例](../docs/vs_simheat_example.md)を参照してください。2本とも v2.6.0 で動作を確認しました。気象には合成データを使ったので、結果の妥当性の確認ではありません。

## ローカルで実行する

数理・ソルバー編は[専用の実行方法](math_solver/README.md#実行方法)を参照してください。以下は操作・モデル構築編の手順です。

1. リポジトリの main をcloneまたはDownload ZIPで取得します（タグ `v2.6.0` に入っているノートは更新前のものです）。
2. Python 3.10以上の環境を用意し、`tutorials/` に移動します。
3. 必要なライブラリを導入してJupyterを起動します。

```bash
python -m pip install --upgrade pip "setuptools>=68,<81" wheel
python -m pip install -r requirements.txt
python -m jupyterlab
```

操作・モデル構築編の01〜18は、教材17を除いてvtsimnx engineを別途起動します。[engineの構築・起動手順](https://github.com/iguchi-lab/vtsimnx/blob/v2.6.0/engine/RUN_FASTAPI.md) に従い、下記の検証版（v2.6.0）にクライアントとengineをそろえてください。クライアントのpip導入だけではengineは起動しません。

| 設定 | 既定値・意味 |
|---|---|
| `VTSIMNX_API_URL` | `http://127.0.0.1:8000`。ノートの `BASE_URL` でも変更できます。 |
| `VTSIMNX_API_KEY` | 認証が必要なengineのAPIキー。環境変数やColab Secretsから渡します。 |
| `VTSIMNX_TUTORIAL_DATA` | 作業フォルダ。別の場所から起動する場合は `tutorials/` の絶対パスを指定します。 |

結果は `results/教材番号/` に保存され、Gitの管理対象から除外されます。各ノートの導入セルを上から順に実行してください。

## Colabで実行する

一覧の「開く」からノートを開きます。数理・ソルバー編の教材はそのまま全セルを実行できます。操作・モデル構築編では、`BASE_URL` をColabから到達できるengineへ変更してください。Colabの `127.0.0.1` はColab自身を指します。認証が必要な場合は、実行ガイドのColab Secretsの例を利用できます。

教材18は入力が見つからないときだけGitHubの固定commitから約5MBのgzを取得します。保存前にSHA-256を確認します。手動で配置した同梱入力もハッシュを確認します。元の実測CSV・気象CSV・風圧係数CSVやDriveのマウントは不要です。

## 検証した範囲

以下は操作・モデル構築編の記録です。数理・ソルバー編は[専用の検証記録](math_solver/README.md#検証と適用範囲)を参照してください。

- 検証日: 2026年12月26日。
- engine / Python client: vtsimnx `v2.6.0`。各ノートの導入セルもこの版を指定しています。最新mainを自動追従する設定ではありません。
- 18教材の既定コードセルをJupyter nbclientで実行し、実際のHTTP APIによる計算・結果取得と図の出力を確認しました。配布ノートの表・図はこのときの結果です。依存関係は専用環境へ一度導入し、セルごとの再インストールだけ省略しました。記録は [notebook_validation_v2.6.0.json](notebook_validation_v2.6.0.json) にあります。
- 同じ教材を、v2.6.0 より後の main（commit `e2934d76`）でも実行し、ノートに表示される表の値が一致しました。
- 教材16は初期開口0.01 m²でのモデル計算です。開口最適化の再現は含みません。
- 教材18の既定セルは1月15日・8月1日の各24時間、隙間倍率1、rh95です。短期間の計算は元の初期値から開始するため、年間計算の同日結果とは一致するとは限りません。年間18条件（潜熱方式3種×隙間倍率6種）は、v2.6.0 で全条件が8760時間完走しました（[条件別の結果](annual18_v2.6.0.csv)）。原典の年間結果との一致は未検証です。
- 教材15の隙間倍率0は、全流量固定0で未知圧力がない境界ケースとして表示します。

### v2.0.0 の記録から変わった点

v2.0.0（2026年12月14日）での実行結果と比べて、次の教材の値が変わりました。ほかの教材の表の値の差は0.001未満です。

| 教材 | 変わった値 | 理由 |
|---|---|---|
| 06 | 最高室温と時刻、室温差 | 初期温度20℃の影響を除くため、同じ1日を5回繰り返して最終日を比べる形に変えた。以前の図では、日射の効果が初期値からの冷え込みに隠れていた |
| 09 | 5分後の濃度 781.4 → 782.0 | 濃度を実体積当たりで扱い、固定流量（基準密度1.2 kg/m³）を20℃の実体積流量に換算するようになった |
| 11 | 全熱交換の排気の絶対湿度 0.00657 → 0.00443 kg/kg（最初の時刻） | 給気へ移した水分を、排気から差し引くようになった |
| 14 | rh95 の潜熱量 2064 → 1484 W（最初の時刻） | ルームエアコンの冷房の吹出温度に下限5℃を設けた。室温は設定の26℃に届かず、約29℃になる |
| 18 | 冬の吹出温度が最大0.03 K | 空調の解き方の変更（許容値の範囲） |

過去の実行記録は、v2.0.0 が [notebook_validation_v2.0.0.json](notebook_validation_v2.0.0.json)、2026年11月15日の commit `5eeffb2` が [notebook_validation.json](notebook_validation.json) と [GitHub版の確認記録](github_package_validation.json) です。

## 原典と入力データ

各教材末尾には原典名と調査時のS番号を残しています。原典の全ファイル台帳と注釈版は管理者のDrive整理資料に保管しています。このフォルダは代表教材の配布単位です。

教材18の入力は25節点・405換気枝・183面・空調1台、2026年の8760時間を含む保存済みモデルです。気象・風圧・スケジュールを含みます。来歴は [house_input_provenance.json](house_input_provenance.json)、ファイル構成とSHA-256は [input_manifest.json](input_manifest.json) に記録しています。

旧版の実行結果をそのまま再現する範囲と、学習用に縮約した範囲は各教材で区別しています。倍率からC値への換算、時刻の意味、単位、助走期間などの条件も各教材の説明を確認してください。
