# builder 配下の整理メモ

> 内部作業メモです。公開仕様ではありません（索引: [`../../docs/internal/README.md`](../../docs/internal/README.md)）。

## 実施済み

- **utils.py**: `series_summary_for_log`、`normalize_number_or_series`
- **heat_sources.py / moisture.py**: 上記を利用。発熱の放射按分は `_append_radiation_branches`
- **thermal.py**: `_scalar_initial_temperature` を `surface_layers` から import
- **surfaces.py 分割**: `surface_constants` / `surface_layers` / `surface_solar` / `surface_radiation`。`surfaces.py` は facade + `process_surfaces`
- **BuildOptions**: `build_options.py` に集約。削除済み `response_method` / `response_terms` の拒否も `reject_removed_response_options`
- **validate.py**: warnings / warning_details の共通パイプライン、必須セクション確認、temp 保存
- **ventilation_fan.py**: 空調と熱交換換気の PQ 判定とつなぎ既定値
- **parsers.py**: 非 dict 入力の読み込みを `load_raw_config` に分離
- **validate_nodes.py**: 枝の端点収集に `parse_chain` を利用

## 残しているもの

- `surfaces.py` は互換のため private ヘルパーを再公開する。テストは定義元モジュールから import する
- `parse` 別名、旧 `humidity_source` dict、`heat_source` / `heat_sources` の両キーは入力互換として維持する
- 面の RC 展開、空調の `calc_x=False`、重複キーのリネーム規則は物理・JSON 契約なので、整理のためだけには変えない
- `intent_lint.py` は builder パイプライン外
