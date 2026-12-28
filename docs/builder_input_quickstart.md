# `vt.run_calc` クイックスタート

サーバーを使わずに計算する場合は[ローカル実行](local_execution.md)を参照してください。ここではHTTPを使い、Python から最小の一室モデルを動かす手順です。入力の意味（ノード、給排気、単位、検査）は先に [入力JSONの組み立て](ai_input_guide.md) を読んでください。

- 対象: `vt.run_calc(base_url, input_data)` を呼ぶ利用者
- このページのゴール: コピーできる最小コードと、典型的な失敗

---

## 1. 前提

- 計算は `vt.run_calc(...)` です。engine の API サーバーが起動している必要があります。
- 入力は JSON 互換の `dict` です。壁・空調・発熱などを足すと、builder が計算用 JSON へ展開します。
- 文書の層と読み順は [ドキュメント案内](README.md) です。

---

## 2. 最小入力テンプレート

```python
import vtsimnx as vt

input_data = {
    "builder": {},
    "simulation": {
        "index": {
            "start": "2026-01-01 01:00:00",
            "end": "2026-01-02 00:00:00",
            "timestep": 3600,
            "length": 24,
        }
    },
    "nodes": [
        {"key": "外部", "t": 5.0},
        {"key": "室1", "calc_t": True, "t": 20.0, "v": 30.0, "thermal_mass": 36216.0},
    ],
    "ventilation_branches": [
        {"key": "外部->室1", "source": "外部", "target": "室1", "type": "fixed_flow", "vol": 30.0 / 3600.0},  # m3/s
        {"key": "室1->外部", "source": "室1", "target": "外部", "type": "fixed_flow", "vol": 30.0 / 3600.0},
    ],
    "thermal_branches": [
        {"key": "外部->室1", "source": "外部", "target": "室1", "type": "conductance", "conductance": 50.0},
    ],
}

result = vt.run_calc("http://127.0.0.1:8000", input_data)
```

---

この例は給排気を各 30 m³/h とし、室の空気熱容量を `thermal_mass` に明示したものである。`v` の指定だけでは熱蓄積は追加されない。外気は既知温度境界で、室温の `t=20` は初期値である。固定流量を与えているため、圧力差から風量を解く例ではない。

## 3. よく使うキーの考え方（利用者目線）

- `builder`
  - builder の挙動切り替え。通常は空 dict（`{}`）で開始し、必要時のみフラグを追加します。
- `simulation.index`
  - 解析期間。配列時系列を使う場合の基準長になります。
- `nodes`
  - 状態点（室、外部、容量、空調など）。`key` は他セクションから参照される識別子です。
- `ventilation_branches`
  - 空気の接続（風量・圧力系）。
- `thermal_branches`
  - 熱の接続（コンダクタンス・発熱など）。
- `surfaces`
  - 壁/床/窓などの面要素を定義し、builder による展開を使う場合に指定します。
- `aircon`, `heat_source`
  - 空調制御と内部発熱を入れる場合に追加します。

---

## 4. 時系列の書き方

- 多くの値は `number`（定数）または `number[]`（時系列）で指定可能です。
- 時系列配列長は原則 `simulation.index.length` に合わせます。スカラー・1要素配列は builder が展開します。`end = start + (length-1)*timestep` とし、開始・終了を含む点数を指定します。
- 典型年で評価開始より前から建物を積分するときは `simulation.warmup.start`（`MM-DD`）。地盤温度の `spinup` とは別です。
- `vt.run_calc` は `pandas.Series` / `DatetimeIndex` も受け取れるため、前処理で `DataFrame` を作る運用と相性が良いです。

---

## 5. まずはこの順で組み立てる

1. `simulation.index` を固定する
2. `nodes` の `key` を確定する
3. `ventilation_branches` / `thermal_branches` の `source` / `target` を接続する
4. 必要なら `surfaces` を追加する
5. 最後に `aircon` / `heat_source` を追加する

この順にすると、参照切れ（存在しないノード名）を早い段階で潰せます。

---

## 6. 典型ミス

- `source` / `target` に存在しない `nodes[].key` を指定する
- 配列長が `simulation.index.length` と一致しない
- 単位が混在する（例: 風量を m3/s と m3/h で混在）
- 最初から全機能を入れて切り分け不能になる

条件を変えて何件も計算するときは、[`vt.run_many`](public_api.md#複数の条件を並列に計算するrun_many) を使うと並列に計算できます。

まずは最小ケースで `vt.run_calc` を通し、要素を段階的に増やす運用を推奨します。

---

## 7. 実行手順（ローカル）

1. APIサーバーを起動する（`engine/RUN_FASTAPI.md` 参照）
2. API URL を設定する
   - `export VTSIMNX_API_URL=http://127.0.0.1:8000`
3. リポジトリのルートで最小サンプルを実行する
   - `python examples/run_calc_minimal.py`

---

## 8. よくあるエラーと対処

- `ConnectionError` / `ReadTimeout`
  - APIサーバー未起動、URL誤り、ポート未公開を確認してください。
  - `run_calc` は既定で10分待ちます。年間計算などがこれを超える場合は、計算条件を確認した上で `timeout=3600` のように秒単位で延長します。
- `source` / `target` の参照エラー
  - `nodes[].key` と完全一致しているかを確認してください（全角半角・大小文字含む）。
- 時系列長の不一致
  - 配列の要素数を `simulation.index.length` に揃えてください。
- まずどこから確認するか分からない
  - `request_output_path` で送信JSONを保存し、最小ケースとの差分を見るのが最短です。

---

## 9. 関連ドキュメント

- 入力の意味: [入力JSONの組み立て](ai_input_guide.md)
- 文書案内: [README.md](README.md)
- 実行サンプル: [`../examples/README.md`](../examples/README.md)
- ノード/ブランチ早見表: [node_branch_schema.md](node_branch_schema.md)
- `surfaces`: [surface_usage.md](surface_usage.md)
- スケジュール: [schedule_usage.md](schedule_usage.md)

### 空調を使う場合

**遠隔 set（特徴）**: `set`（制御対象室）と `in`/`out`（吸込・吹出）は分けられます。例: エアコンは階間、温度制御は LDK。階間→LDK の換気などがあれば未設置室も制御できます。詳細は[空調のモデルと制御 §1](aircon.md#1-空調機の接続と入力条件)。

#### DUCT_CENTRAL の注意

- 発停、能力上限、風量の順に判定し、前の段階が変わるたびに換気・熱・湿気を解き直します。条件を満たす場合は、風量（ファン速度）まで圧力・温度と同時に解きます（[解法の自動選択](../engine/docs/auto_hvac.md)）。
- 正の `ac_spec.Q.<mode>.rtd` [kW] と `V_inner.<mode>.dsgn` [m³/s] が必要です。制御用最低能力は任意の `ac_spec.min_process`（未指定時は定格の 10%）、負荷0時の風量は任意の `vol_zero` です。詳細は[全館空調の風量制御](duct_central_airflow_control.md)を参照してください。
- 判定条件の規範は[仕様 第十一章](specification/11_equipment.md)、実装の説明は[空調制御](../engine/docs/aircon_control.md)です。

### 熱交換換気を使う場合

- `heat_recovery_vent` で顕熱（`sensible`）または全熱（`total`）を追加できます。
- OA/SA/RA/EA を別ノードに分けられ、固定風量または給気・排気それぞれのファン PQ を使えます。
- 詳細と入力例は[熱交換換気（顕熱・全熱）](heat_recovery_vent.md)を参照してください。
