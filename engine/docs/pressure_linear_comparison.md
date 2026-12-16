# 換気 Newton 法の線形解法比較

実験用。実行前に環境変数 `VTSIMNX_PRESSURE_LINEAR` を指定する。未指定時と未知の値は従来の SparseQR。連成精密化と Ceres の解法は変更しない。

| 値 | 使用条件 |
|---|---|
| sparse_qr | 従来の疎 QR |
| dense_lu | 256 未知数以下の正方行列。部分ピボット選択 |
| dense_ldlt | 256 未知数以下の対称な正定値または負定値行列 |
| sparse_lu | 正方行列。疎構造が同じ間は構造解析を再利用 |

256 は密行列のメモリ使用量に対する実験上の上限。性能の切替点は未確定。適用条件外、分解失敗、非有限の解、または線形残差の最大絶対値が右辺の最大絶対値の 1e-9 倍を超える場合は同じ反復で SparseQR に戻す。直線探索、物理収支判定、Newton 不合格時の Ceres 再試行は共通。

出力 metrics の pressure_linear_calls は Newton 内の線形求解回数。pressure_linear_alternate は指定した追加解法で方向を得た回数。差が QR 使用回数。pressure_linear_rectangular と pressure_linear_asymmetric は追加解法での長方形判定と LDLT の非対称判定の回数。pressure_linear_ms はヤコビアン組立後から方向算出までの時間で、密行列への変換、条件判定、QR への再試行を含む。pressure_ms に含まれるため合算しない。
