# サーバー／ソルバ依存の固定

実行環境の再現は次を正本とする。

| 種類 | 正本 |
|---|---|
| OS | Ubuntu 24.04（CI `runs-on` / `engine/Dockerfile` の `FROM`） |
| C++ ビルド apt | [`engine/scripts/install_solver_apt_deps.sh`](../scripts/install_solver_apt_deps.sh) |
| Python パッケージ | リポジトリルート [`pyproject.toml`](../../pyproject.toml) の `.[engine]` |
| コンテナ起動 | [`engine/Dockerfile`](../Dockerfile) |

ビルドスクリプトがインストールする apt パッケージ

- `build-essential`
- `cmake`
- `libeigen3-dev`
- `libsuitesparse-dev`

GitHub Actions のジョブも上記スクリプトを呼ぶ。運用メモは [`RUN_FASTAPI.md`](../RUN_FASTAPI.md)。

### Eigenのみの軽量構成（任意）

通常のビルドはこれまでどおり SuiteSparse/KLU を利用できる。KLUを使わないと明示した場合のみ、依存導入とCMakeの設定をそれぞれ切り替える。

```bash
VTSIMNX_APT_ENABLE_KLU=0 bash engine/scripts/install_solver_apt_deps.sh
cmake -S engine/solver -B build-eigen -DCMAKE_BUILD_TYPE=Release -DVTSIMNX_ENABLE_KLU=OFF
cmake --build build-eigen --parallel 3
ctest --test-dir build-eigen --output-on-failure
```

`VTSIMNX_APT_ENABLE_KLU` は apt 依存導入だけを切り替える（既定 `1`）。CMakeの `VTSIMNX_ENABLE_KLU` とは独立であり、両方の指定が必要。既に導入済みのSuiteSparseをアンインストールする処理はない。Eigenのみの構成は数値バックエンドと計算時間が異なり得るため、実測に基づいて選択する。物理モデルと収束基準は変えない。
