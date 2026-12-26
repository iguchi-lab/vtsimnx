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

GitHub Actions のジョブも上記スクリプトを呼ぶ。運用メモは [`RUN_FASTAPI.md`](../RUN_FASTAPI.md)。

### Eigenのみの標準構成

熱直接法は Eigen::SparseLU および既存の Cholesky 解法を使用する。SuiteSparse/KLU の導入や選択設定は不要。

```bash
bash engine/scripts/install_solver_apt_deps.sh
cmake -S engine/solver -B build-eigen -DCMAKE_BUILD_TYPE=Release
cmake --build build-eigen --parallel "$(nproc)"
ctest --test-dir build-eigen --output-on-failure
```

既に導入済みのパッケージをアンインストールする処理は行わない。
