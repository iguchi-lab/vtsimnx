# vtsimNX の変更手順

## 設計上の約束

- 換気、熱、水分、コイルの保存則と空調の運転方向を優先する。単位と符号を明示し、残差と解析微分で物理式を共用する。数値微分は照合用。
- 縮約 PTX＋空調 MCP、適用可能な連成方式、逐次法への自動切替を維持する。失敗した試行の状態を採用しない。特定の住宅、時刻、気象への例外を設けない。
- 収束許容値、反復上限、物理収支基準、複雑度の上限を緩めない。試行状態の変更を非 const 操作で明示する。
- 整理作業で `engine/acmodel` の機器特性、COP・消費電力式、定格値、コイルの除湿式を変更しない。物理モデル変更は根拠と独立検証を伴う別の検討とする。
- [比較設定](engine/docs/solver_env_vars.md)は通常すべて未設定。コイル入力定数・ダクト定格検査規則の変更後はルートで `python engine/tools/generate_aircon_rules.py` を実行する。

## 検証と提出

1. 最新 main と対象差分を確認する。関連変更はまとめ、既存の利用者の編集を残す。
2. [CI](.github/workflows/ci.yml) と同じ構成で Release をビルドし、ビルド先で `ctest --output-on-failure` を実行する。`engine` で `python -m pytest tests_py -m "not perf"`、ルートで `python -m pytest vtsimnx/tests` を実行する。複雑度だけの確認は `engine` で `python -m pytest tests_py/test_solver_complexity.py`。
3. ソルバー整理では同一入力で東京年間32条件を比較する。時系列、電力量、運転、収支、反復、求解経路、計算時間を確認する。差が出たら原因を特定する。
4. 検証専用ワークフローと非公開気象を製品差分に入れない。PR に対象 SHA、試験、未確認事項を記す。マージ時は検証した HEAD を指定し、マージ後 CI も確認する。
