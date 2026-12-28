# サーバーを使わずに計算する

手元のPC、研究室の計算機、クラウド上の仮想マシン、AIが操作する実行環境のいずれでも、計算機側に同じソルバを用意します。以下はLinuxのシェルで、[一室の例](../examples/ai_input/minimal_room.json)を計算する手順です。

## 初回の準備

Ubuntu 24.04 なら、開発環境の例は次のとおりです。インストール済みのものは省けます。

```bash
sudo apt-get install git python3-venv python3-pip build-essential cmake libeigen3-dev
git clone https://github.com/iguchi-lab/vtsimnx.git
cd vtsimnx
git rev-parse HEAD
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[local]"
cmake -S engine/solver -B engine/build -DCMAKE_BUILD_TYPE=Release -DVTSIMNX_BUILD_CPP_TESTS=OFF
cmake --build engine/build --parallel 2 --target vtsimnx_solver
```

版を固定する場合は、クローン後、インストール前に対象のタグやコミットをチェックアウトします。Eigenを別の場所に配置した場合は、設定時に `-DEigen3_DIR=/path/to/cmake-directory` で `Eigen3Config.cmake` のあるディレクトリを指定します。メモリが足りなければ並列数を1にします。テスト用ターゲットを外しても計算機能は変わりません。

ビルド済みソルバが使える環境では、C++のビルドの代わりに同じ版の実行ファイルを `engine/build/vtsimnx_solver` に置けます。対応OS・CPU・ランタイムと出所を確認してください。[CIの配布候補と依存関係](../engine/docs/solver_only.md)も参照してください。

## 入力を検査して実行する

新しい端末ではリポジトリのルートへ移り、仮想環境とソースの参照先を設定します。以下のコマンドは同じ端末で順に実行します。

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/engine${PYTHONPATH:+:$PYTHONPATH}"
input=examples/ai_input/minimal_room.json
python -m app.cli "$input" --validate-only --unknown-keys error
python -m app.cli "$input" --quiet --unknown-keys error --output result.json
```

最初の検査で `ok` が真であることを確認します。CLIの終了コードは成功が0、計算エラーが1、入力・検査エラーが2です。検査だけでは収束や物理的妥当性は分かりません。

## 室温を読み出す

CLIが書く `result.json` は計算結果への案内を含みます。実際の系列は結果フォルダにあります。次は標準の保存先を使う例です。

```bash
python - <<'PY'
import json
from pathlib import Path
import numpy as np

response = json.loads(Path("result.json").read_text(encoding="utf-8"))
print("警告", response.get("warnings", []))
result = response["result"]
if result.get("status") != "ok":
    raise SystemExit(result.get("error", "計算未完了"))
folder, = Path("engine/work/runs").glob("*/" + result["artifact_dir"])
schema = json.loads((folder / "schema.json").read_text(encoding="utf-8"))
keys = schema["series"]["thermal_temperature"]["keys"]
path = folder / result["result_files"]["thermal_temperature"]
t = np.fromfile(path, dtype="<f4").reshape(result["index"]["length"], len(keys))
print(folder)
print("室1 [℃]", t[:, keys.index("室1")])
PY
```

室温は約7.15℃、5.31℃です。初期室温20℃は最初の更新の出発点です。[熱収支からこの値を確かめる](calculation_guide.md#一室の温度を手計算する)ことができます。別の入力では、出力項目・節点名・評価期間をそのモデルに合わせます。

## 展開済みの入力を別の計算機で実行する

壁や機器の指定を含む raw JSON はビルダーに渡します。次の例ではビルダーの応答から `config` だけを取り出して、計算用JSONにします。

```bash
python -m app.cli "$input" --build-only --unknown-keys error --output built.json
python - <<'PY'
import json
from pathlib import Path
built = json.loads(Path("built.json").read_text(encoding="utf-8"))
if not built["ok"]:
    raise SystemExit(built["issues"])
Path("expanded.json").write_text(json.dumps(built["config"], allow_nan=False), encoding="utf-8")
PY
engine/build/vtsimnx_solver expanded.json output.json
```

この例では最後の1行だけを別の計算機で実行できます。その場合は実行ファイルと `expanded.json` を転送し、実行ファイルのパスを合わせます。別ファイルの時系列を参照する入力では、参照ファイルも相対位置を保って渡します。ソルバ単体の出力では **最上位の** `status` と `artifact_dir` を確認します。CLIの `result.status` とは階層が違います。

## 実行環境の選び方

- AIに依頼する場合は、[実行依頼の例](ai_authoring.md)を使います。端末、書き込み先、実行ファイルが利用できるかを確認します。
- ソースやバイナリを置けない端末からは、利用可能な[HTTPサーバーを呼び出す方法](builder_input_quickstart.md)があります。
- 再計算のために、入力、気象、版、ソルバの出所、ログ、結果JSONと結果フォルダを一緒に保管します。比較では同じ入力を再使用します。
