# #420 データ構造・メモリ・出力効率化：①計測手順

比較基準: [#417 完了時の main 546ba96](https://github.com/iguchi-lab/vtsimnx/commit/546ba96503e4c7950a895c2dbf5c3255a7800c15)。物理式、制御、許容値、既存の出力系列と列順を変更しない。

## 計測方法

GitHub Actions の Tokyo paired annual validation で profile を選ぶ。初回は
断熱等級4、隙間倍率8、全館05p・個別ac4、従来・湿り空気方式の年間4条件。
基準・候補の通常実行を同じマシンで交互に3回、候補の詳細計測を別に3回、
メモリ確保計測を基準・候補で別々に1回実行する。通常実行の中央値だけを
性能比較に使い、計測ONの時間は計測負荷の確認用とする。

入力・バイナリ・全bin・schema.jsonのSHA-256、全系列の容量、プロセスの
壁時計時間・ピークRSS (GNU time, KiB)、監査結果と各試行の値を保存する。
全系列・スキーマの完全一致が条件。CPU・コンパイラ・コミットも保存する。
気象ファイル照合、Releaseビルド、同一CPU上での実行は既存比較と同じ。

## 排他的な処理時間の区分

環境変数 VTSIMNX_DATA_PROFILE を設定した CLI の timings に、固定長の
集計結果 data_profile_* を追加する（通常は出力しない）。入れ子の子時間は
親から引く。時刻別の計測レコードを増やさない。

- initialization: 最初の解析・ネットワーク構築と空調モデル準備
- series_update: 時変入力の反映
- retry_capture/restore: タイムステップ丸ごとの再試行用退避・復元
- state_capture/restore: 温度・湿度・吸放湿量等の反復状態の保存と復元
- pressure_thermal: 圧力・熱・熱交換・移流の順次計算と周辺処理
- humidity/concentration: 湿気・濃度ソルバの処理
- aircon_control: 空調外側制御
- convergence: 温湿度変化量、内側連成合否、最終受理検査等
- collect: 出力値の収集、空調電力/COPの計算等（convert以外）
- convert: doubleからfloatへの変換と配列準備
- diagnostics: 過飽和の時刻別記録
- write: スキーマ・バイナリ書出し・最終flush
- other: 未分類。Newton予測、連成補助処理、その他の診断や管理処理を
  含み得る。純粋な物理計算や無駄な処理と推定してはいけない。
- close_files: ファイルclose（simulation_totalの外なので区分合計から除外）

上記の simulation_total 内の区分合計が総時間と整合することを確認する。
既存 metrics の圧力・熱・湿気・空調の時間も別に保存するが、上記区分と
重複するため足し合わせない。詳細な計測を有効にした時間は通常性能値ではない。

## メモリ

GNU glibc の libmemusage.so を solver のみに LD_PRELOAD し、通常の計時から
分離する。malloc/calloc/realloc の呼出し数、報告バイト、失敗回数、
heap total/peakを保存。realloc の報告量を含む累積値であり、現在の確保量や
RSSと同一ではない。memalign、mmap等、フック対象外の確保は含まれない。
ピークRSSは別途通常実行から取得する。

実測後に②〜⑤・⑨を優先度順に検討する。構造変更の採否は計測自体の
オーバーヘッド、出力一致、効果量を評価して決定する。
