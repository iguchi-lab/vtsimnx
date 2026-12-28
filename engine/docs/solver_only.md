# Solver-only / local / server / development

同じ C++ ソルバを使用し、計算機能・収束条件は変更しない。対象は初期 Linux x86_64（Ubuntu 24.04 でビルド）。別の OS/ABI での動作は保証しない。

| 構成 | 使うもの |
|---|---|
| solver-only | 展開済み JSON、C++ 実行バイナリ、OSの標準C++ランタイム |
| local | solver + ソース checkout + Python `.[local]`（builder/CLI） |
| server | local + `.[engine]`（HTTP API） |
| development | 上記の必要範囲 + `.[dev]` と C++ テスト |

## 軽量ソースビルド

C++17 コンパイラ、CMake、make、および Eigen 3.4.0 の展開済みヘッダーと CMake config が必要。CI の配布候補は Ubuntu の `libeigen3-dev=3.4.0-4build0.1` を用い、nlohmann/json 3.12.0 はリポジトリ同梱を使用する。apt や Docker は配布物を受け取った利用者には不要。

source-bundle.tar.gz を展開し、source.tar.gz を同じ作業場所に展開してから実行する。 

```bash
mkdir work && cd work
tar -xzf ../source-bundle.tar.gz
sha256sum -c --quiet SHA256SUMS
tar -xzf source.tar.gz
cmake -S engine/solver -B build-solver -DCMAKE_BUILD_TYPE=Release \
  -DVTSIMNX_BUILD_CPP_TESTS=OFF \
  -DEigen3_DIR="$PWD/eigen-root/usr/share/eigen3/cmake"
cmake --build build-solver --parallel "$(nproc)" --target vtsimnx_solver
engine/build/vtsimnx_solver minimal_expanded.json output.json
```

CIではソースと依存を事前に取得し、外部ネットワークを遮断した非root環境で同手順を実行し、短期ケースも計算する。`source-commit.txt` はソースの生成元（archive 自体には .git は含まれない）。ビルド設定だけで物理機能を削除しない。

## ビルド済み実行物

`solver-only.tar.gz` の実行バイナリは、通常CIのC++テストを通過した `solver-release` とバイト単位で同一とする（軽量ソースビルドの実行ファイルに置換しない）。展開し、同梱の `SHA256SUMS` を確認後、`./vtsimnx_solver minimal_expanded.json output.json` を実行する。Python、管理者権限、EC2/APIキーは不要。 `build-info.txt` はソースcommit、依存版、ファイル容量、動的リンク、要求GLIBC/GLIBCXXを記録する。再ビルドではコンパイラやビルド環境により実行速度が異なり得るため、速度基準は通常CIの実行物とする。ログと `output.json` の status、artifact を確認する。配布物はGitHub Actions内で検証する候補であり、正式Release assetに自動公開しない。

raw JSON からモデルを展開する場合は [ローカルCLI](../../docs/local_execution.md) を使う。rawと展開済みJSONを混同しない。
