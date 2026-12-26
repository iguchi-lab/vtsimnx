# 公開 API の安定性

> **方針** — 文書案内は [README.md](README.md)。入力の意味は [入力JSONの組み立て](ai_input_guide.md)。

`vtsimnx` ルートから再エクスポートする記号の安定性区分です。機械可読な一覧は `vtsimnx.api_stability`（`STABLE` / `EXPERIMENTAL` / `DEPRECATED`）です。HTTP の `/validate`・`/build`・`/runs` は engine 側の契約であり、[api_reference.md](../engine/docs/api_reference.md) を見てください。

## 区分

| 区分 | 意味 | 互換保証 |
|---|---|---|
| **stable** | 推奨の公開面 | MINOR/PATCH で破壊しない。破壊は MAJOR |
| **experimental** | 便利だが契約未固定 | 予告なく変更しうる |
| **deprecated** | 廃止予定 | `remove_in` まで残し、アクセス時に `DeprecationWarning` |

## stable

| 記号 | 戻り値 / 備考 |
|---|---|
| `run_calc` | 既定で `CalcRunResult`（`as_result=True`）。`as_result=False` で生 dict |
| `wait_for_run` | 既存runの結果取得を再開。`as_result=True` で `CalcRunResult`、既定は互換用の生 dict |
| `CalcRunResult` | 遅延ロード結果コンテナ（`raise_on_error` 可） |
| `RunCalcAPIError` | API エラー |
| `get_artifact_file` | `Path` / bytes / DataFrame（`.f32.bin` は DataFrame） |
| `get_artifact_bytes` | `bytes` |
| `__version__` / `get_version` | `str`（正本は `pyproject.toml`） |
| `units` | 単位定数モジュール |

`run_calc` の戻り値モード:

| 引数 | 意味 |
|---|---|
| `as_result=True`（推奨・既定） | `CalcRunResult`（DataFrame は遅延ロード） |
| `as_result=False` | API レスポンス dict |
| `with_dataframes=...` | `as_result` の旧別名（`DeprecationWarning`） |
| `raise_on_error=True` | 系列/ログ取得失敗を例外にする（既定は `errors` に記録して `None`） |
| `timeout=600.0` | `/runs` のポーリング打ち切り時間[s]。v1.7.5以降の既定は10分 |

`timeout` はソルバ内部の反復回数や時間刻みを変えず、クライアントが計算完了を待つ上限だけを定める。
年間計算など10分を超える可能性がある場合は、想定実行時間に合わせて明示する。

```python
result = vt.run_calc(base_url, input_data, timeout=3600)  # 最大1時間待つ
```

通信断・待機タイムアウト後は、例外の `detail["run_id"]` を使って結果取得だけを再開できる。
再投入は行わず、既存のジョブをGETでポーリングする。

```python
result = vt.wait_for_run(base_url, saved_run_id, as_result=True,
                         timeout=3600, api_key=api_key)
temperature = result.get_series_df("thermal_temperature")
```

`as_result=True` は `run_calc` と同じ遅延ロード結果を返し、保存済み結果のindexから日時を復元する。
元の入力を再送する必要はない。認証キーは遅延取得にも引き継ぐ。`raise_on_error=True`、
`output_path="result.json"` も指定できる。
従来の `wait_for_run(...)` は既定の `as_result=False` によりAPIレスポンスdictを返す。

成果物まわりの追加 stable（`vtsimnx.artifacts` から）:

| 記号 | 備考 |
|---|---|
| `ArtifactClient` | manifest / schema キャッシュ付き取得 |
| `decode_f32_series` | f32.bin → DataFrame（HTTP 非依存） |
| `ArtifactNotFound` / `ArtifactDecodeError` / `ArtifactHTTPError` | 例外（`KeyError` / `ValueError` 互換サブクラスあり） |

`.f32.bin` 復元後の DataFrame は `df.attrs["unit"]` / `df.attrs["series"]` に単位情報を付与します（`vtsimnx.units.SERIES_UNITS`）。

推奨 import:

```python
import vtsimnx as vt
from vtsimnx.artifacts import ArtifactClient, decode_f32_series

result = vt.run_calc(...)
print(vt.get_version())
```

## experimental

### 複数の条件を並列に計算する（`run_many`）

`run_many` は、条件を並列に計算し、終わったものから順に返す。終わった条件からファイルへ保存しておけば、途中で止めても、済んだ分は残る。

```python
from pathlib import Path
import vtsimnx as vt

out = Path("results")
out.mkdir(exist_ok=True)

def make_case(gap):
    """必要になったときに入力を作る。"""
    return lambda: build_input_data(gap_scale=gap)

cases = {f"gap{gap}": make_case(gap) for gap in (0, 0.5, 1, 2, 4, 8)}
# 保存済みの条件を除くと、続きから再開できる
todo = {name: case for name, case in cases.items() if not (out / f"{name}.csv").exists()}

for case in vt.run_many(base_url, todo):
    if not case.ok:
        print(case.name, "失敗:", case.error)
        continue
    case.result.get_series_df("aircon_power").to_csv(out / f"{case.name}.csv")
    print(case.name, "完了")
```

- `cases` は `{名前: config}` か `(名前, config)` の並び。config には、`run_calc` と同じ dict・ファイルのほか、config を返す引数なしの関数を渡せる。関数は投入の直前に1件ずつ呼ぶので、条件が多くても、全条件の入力を同時にメモリへ置かずに済む。
- 失敗した条件は `case.error` に例外が入り、ほかの条件は続ける。ループを途中で抜けると、残りの計算を取り消す。
- 同時に計算する数は、サーバーの `VTSIMNX_MAX_WORKERS`（既定1）で決まる。計算機のコア数を目安に設定する。`parallel` は同時に投入する件数で、既定は `VTSIMNX_MAX_WORKERS` に、次に始める1件を加えた数。
- 年間計算の全出力は1条件で約450 MBになる。サーバーは成果物の合計が上限（`VTSIMNX_ARTIFACT_MAX_TOTAL_BYTES`、既定50 GB）を超えると古いものから消すので、条件が多いときは `simulation.output_selection` で系列を絞り、必要な系列はループの中で取得する。
- `case.result.config` には、日時の復元に使う `simulation` だけを残す。

### その他

日射・快適性・I/O・材料・スケジュールなど。トップレベル再エクスポートは互換のため残していますが、
本番コードでは可能な限りサブモジュールから import してください。

例: `from vtsimnx.archenv import solar_gain_by_angles`

気象などのファイルを読む `read_json`・`read_csv`・`read_hasp` は `vtsimnx.utils` にあります。

標準住宅は `vt.standard_house`（`vtsimnx.models.standard_house`）。室・層・換気・空調などを名前で選び、気象は呼び出し側で載せる。`h.available()` で登録名を見る。換気は `h.ventilation["24h"]`、空調は `h.aircon["ac4"]` を選んだあとリストを編集して差し替える。助走開始日は `h.WARMUP_START`（`simulation.warmup.start`）。

archenv の DataFrame 列名は英語キーが正本です（`vtsimnx.archenv.columns`）。
`calc_R` / `calc_C` / `calc_RC` および `_alt_deg_from_sin` 等はパッケージ公開面から外しています（`vtsimnx.archenv.comfort` 内の `_calc_*` を参照）。

## deprecated（廃止予定）

廃止予定のトップレベル名は今はありません。

v1.2.0 から廃止予定だった次のトップレベル名は、v2.1.0 で削除しました。同じ名前を `vtsimnx.schedule` から使ってください。内容は変わりません。

`make_8760_data`、`ac_mode`、`pre_tmp`、`pre_rh`、`vol`、`sensible_heat`

```python
# 削除済み（ImportError）
from vtsimnx import make_8760_data

# 代わりの書き方
from vtsimnx.schedule import make_8760_data
```

この区分は API の互換性に関する方針であり、物理モデルの妥当性を認証するものではない。研究利用時はパッケージ版に加え、実行した engine の commit・設定と [検証範囲](validation_strategy.md) を記録する。

## 単位

温度・圧力・流量・熱流などの単位は [`units.md`](units.md) および `vtsimnx.units` を参照してください。
OpenAPI / Pydantic スキーマでは `json_schema_extra.unit` に同じ表記を載せます。

## 成果物の空系列（v1.7.4以降）

`schema.json` の `series.<name>.keys=[]` は対象キーがなく、列数0であることを表す。
対応するfloat32 binは0バイトで、クライアントは形状 `(時刻数, 0)` のDataFrameとして復元する。
スカラー1列や時刻数0として扱わない。独自の読込み処理でもschemaのキー数から列数を決める。
実装は `vtsimnx/artifacts/_schema.py` と `_decode.py` を参照する。
