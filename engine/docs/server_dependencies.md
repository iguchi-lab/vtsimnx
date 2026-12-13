# サーバー／ソルバ依存の固定

実行環境の再現は次を正本とする。

| 種類 | 正本 |
|---|---|
| OS | Ubuntu 24.04（CI `runs-on` / `engine/Dockerfile` の `FROM`） |
| C++ ビルド apt | [`engine/scripts/install_solver_apt_deps.sh`](../scripts/install_solver_apt_deps.sh) |
| Python パッケージ | リポジトリルート [`pyproject.toml`](../../pyproject.toml) の `.[engine]` |
| コンテナ起動 | [`engine/Dockerfile`](../Dockerfile) |

apt パッケージ一覧（スクリプトと同じ）:

- `build-essential`
- `cmake`
- `libboost-dev`
- `libeigen3-dev`
- `libceres-dev`
- `libsuitesparse-dev`

GitHub Actions のジョブも上記スクリプトを呼ぶ。運用メモは [`RUN_FASTAPI.md`](../RUN_FASTAPI.md)。
