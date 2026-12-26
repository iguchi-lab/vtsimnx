### tests_py（Python用テスト）
このフォルダは **Python（FastAPI / builder / Pythonラッパ）用のテスト**です。

### 実行方法
`engine/` で以下を実行します（リポジトリルートの `pytest` は `vtsimnx/tests` を実行します）。

```bash
cd engine
pytest
```

`engine/pytest.ini` で `testpaths = tests_py` を設定しているため、`pytest` はこのフォルダ配下のみ収集・実行します。

物理基準ケースのみ:

```bash
python -m pytest tests_py -m physics
```

性能履歴のみ:

```bash
python tests_py/perf/run_bench.py --output /tmp/perf_report.json
python -m pytest tests_py -m perf
```

非物理・非性能（builder / API 等）のみ:

```bash
python -m pytest tests_py -m "not physics and not perf"
```

### 変更の前後で計算結果を比べる

`../tools/compare_solvers.py` は、2 つのソルバに同じ入力を渡して、計算の成否・結果・時間の違いを表にします。公開 CI の `compare-results` ジョブが C++ を変えた PR で実行し、PR のコメントに結果を出します。

- 比べる入力は、このフォルダのテストが実行中にソルバへ渡したもの全部と、住宅1棟などの 10 ケース（同ツールの `house_inputs`）。**ソルバを呼ぶテストを足せば、比べる対象も増えます**
- 気象は、リポジトリにある入力のものと合成気象だけを使います
- 失敗にするのは、計算できていたものが計算できなくなった場合だけ。結果の違いは、意図した変更かどうかを人が判断します
- 比べるのはソルバだけです。入力の組み立て（`engine/app/builder`）の変更による違いは出ません

手元での使い方は、ツールの先頭の説明を参照してください。

### どこまでカバーしているか（現状）

- **builder**: parse（`||`, `&&`, `A->B->C`展開）/ surfaces展開 / aircon展開 / thermal_mass→capacity変換 / validation（未知キー削除、type推定、重複key処理、廃止した応答係数入力の拒否）
- **API層**: `/run` のI/Oやgzip受理など（solverはモック）
- **solver_runner**: IOパス/後始末/エラーハンドリング（solverバイナリ有無でskipするテストあり）
- **物理回帰（`physics/`）**: pytest marker `physics`。公開 CI の `physics-regression` ジョブで実行
  - golden に加え、エネルギー/質量収支残差・非負制約・収束ログ・NaN/Inf 不在を明示検証
  - 許容値の根拠: `physics/tolerances.py`
  - カテゴリ: 単室熱収支、RC 法のU値指定、複数室換気、日射/夜間放射、湿気、汚染物質、空調 ON/OFF、硬い圧力網、極端パラメータ、時間刻み収束
- **性能履歴（`perf/`）**: pytest marker `perf`。公開 CI の `perf-history` ジョブで実行
  - 代表ケースの builder/solver 時間、最大メモリ、LU 再構築、空調再計算、artifact サイズを記録
  - LU 再構築回数と空調再計算回数の大幅退行は合否、壁時計・メモリ・artifact は WARNING

### C++（solver）のテストについて
C++ 側のテストは `pytest` とは別系統（CMake/ctest）で実行します。  
詳細は `../docs/cpp_test_catalog.md` および公開 CI の `cpp-solver` ジョブを参照してください。
