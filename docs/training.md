# 本番データでの学習手順

## 0. 必要なもの

| 項目 | 目安 |
|---|---|
| ディスク | 約 110 GB（LibriSpeech 約 60 GB、DNS5 雑音 58 GB（展開後）、MUSAN 11 GB、RIR 約 3.6 GB） |
| GPU | 推奨。学習ループは CPU でも動く（4 コアで `base` は約 1 秒/ステップ、バッチ 8 × 2 秒） |
| CPU コア | データはオンザフライで混ぜるので、DataLoader のワーカー数（`num_workers`）ぶんのコアが必要 |
| Python | 3.10 以上。`pip install -e ".[train,eval,dev]"` |

## 1. データの取得とマニフェスト作成

```bash
bash scripts/prepare_production.sh
```

このスクリプトがやること:

| 用途 | データ | ライセンス | 分け方 |
|---|---|---|---|
| 主話者・競合話者 | LibriSpeech train-clean-100/360（学習）、dev-clean（検証）、test-clean（テスト） | CC BY 4.0 | 話者単位。各分割の中で 70 % を主話者、30 % を競合話者専用にする（重複なし） |
| 雑音（学習・検証） | DNS5 noise_fullband（AudioSet, Freesound） | CC BY 4.0 / CC0 | ファイル単位で 98:2 |
| 雑音（テスト） | MUSAN noise | ページの表記は CC BY 4.0（ファイルごとの LICENSE あり） | 全部テスト用。学習とは出所が違う雑音で測る |
| 残響 | SLR28 のシミュレーション RIR（SLR26 と同一）と実測 RIR | Apache-2.0 | シミュレーションは部屋単位、実測はファイル単位で 90:5:5。等方性雑音の録音は除く |

最後に、固定のテストセット（13 条件 × 200 件 × 4 秒）を `data/testset` に書き出します。
あわせて、チェックポイント選択用の dev セット（同じ 13 条件 × 40 件、**val 分割**から作るので話者も雑音もテストと重なりません）を `data/devset` に書き出します。

> **DNS 雑音の取得元:** 既定では DNS4 のホスト（`dns4public.blob.core.windows.net`）の `noise_fullband` を使います。
> 2026-12-26 に 9 アーカイブすべてへ接続できることを確認し、`audioset_000` と `freesound_000` は実際に取得して学習に使いました。
> DNS5 側のアーカイブと中身が同一かどうかは確認していません。別のホストを使うときは環境変数 `DNS_NOISE_URL` を指定してください。

## 2. 学習

```bash
python -m nbvoice.train --config configs/train/default.yaml --out runs/base_v1
```

- `configs/train/default.yaml`: `base`（213K パラメータ）、30 万ステップ、バッチ 32、lr 1e-3、cosine。
- 競合話者を入れる割合は `configs/data/production.yaml` の `p_interferer` で変えられます（初期値 0.6）。
- 検証は 5,000 ステップごとです。ログは `log.jsonl`、最良のステップと値は `summary.json` に出ます。
- `best.ckpt` は `select_metric` が最良のときに保存します。`default.yaml` では **dev セットの PESQ-NB**（`dev_pesq_nb`、A/B/C グループの平均）です。
  - 検証損失（`val_loss`）は損失の重みや学習データの混ぜ方で尺度が変わるので、設定を変えた学習どうしを比べられません。そのため dev セットの指標で選びます。
  - dev セットの指標は `dev_pesq_nb` / `dev_stoi` / `dev_si_sdr`（全体）と `dev_A_pesq_nb` など（グループ別）としてログに出ます。
  - 複数の指標を重みつきで足したいときは `train.dev.score`（例 `{pesq_nb: 1.0, stoi: 5.0}`）を書き、`select_metric: dev_score` にします。
  - テスト分割から作ったセットを dev に指定するとエラーで止まります（テストセットへの漏れを防ぐため）。
  - コマンドラインでは `--dev <dir>` と `--select-metric <name>` で上書きできます。
- デバイスは既定（`train.device: auto`）で、CUDA が使えれば GPU、なければ CPU です。`--device cpu` などで指定できます。GPU での動作はまだ確認していません。
- 中断した学習は、同じコマンドに `--resume` をつけると `last.ckpt`（検証のたびに保存）から続きます。データの乱数は引き直すので、中断しなかった場合と完全には一致しません。
- `--resume` をつけずに同じ `--out` で始めると、`log.jsonl` は上書きされます。
- 勾配が有限でないステップは更新を飛ばし、回数を `skipped` としてログに出します。
- 設定は `--set train.lr=0.0005` のように上書きできます（何度でも指定可）。
- 既定で無効のオプション（短い学習では効果が確認できませんでした。[results.md](results.md) の「損失と EMA の比較」を参照）:
  - `train.ema_decay`: 重みの指数移動平均。有効にすると、平均した重みで検証・選択・保存をします。
  - `train.loss.spec_level_dbfs`: スペクトル損失を計算する前に音量をこの値（dBFS）にそろえます。
- Python から呼ぶときは `nbvoice.train.train(cfg, out, on_eval=...)` を使います。`on_eval(step, record)` は検証のたびに呼ばれ、ここで例外を投げると学習が止まります（Optuna の枝刈りなど）。

> 30 万ステップは出発点として置いた値で、実測に基づくものではありません。収束の様子を見て調整してください。

### 小さな実データで設定を比べる

本番の前に CPU だけで設定を比べるための、小さなデータと設定があります（4 コアで学習 約 95 分）。

```bash
bash scripts/prepare_ablation.sh     # データ取得、マニフェスト、dev / テストセット
bash scripts/run_ablation.sh         # 3 設定 × 2 シード
```

設定ごとに複数のシードで学習し、`scripts/compare_seeds.py` でシード平均どうしを比べます。
同じ設定のシード違いの差も必ず見てください。信頼区間には、シードによるばらつきが含まれません。

## 3. 書き出しと評価

```bash
python -m nbvoice.export_onnx --ckpt runs/base_v1/best.ckpt --out runs/base_v1/model.onnx
bash scripts/setup_hush.sh external/hush          # 初回のみ。pip install DeepFilterLib も必要
python scripts/compare_hush.py --testset data/testset --onnx runs/base_v1/model.onnx \
    --ckpt runs/base_v1/best.ckpt --hush-dir external/hush --out results/compare_base_v1.json
```

`results/compare_base_v1.md` に、パラメータ数・ファイルサイズ・RTF と、条件ごとの PESQ-NB / STOI / SI-SDR が出ます。
RTF は CPU を占有した状態で測らないと正しい値になりません。学習と同時に走らせないでください。

### 誤差の扱い
- 表には、グループ別と全体の平均に **95 % ブートストラップ信頼区間**（条件ごとに件数を復元抽出、2,000 回）をつけています。
- グループの値は条件の平均、全体の値はグループの平均です（グループごとの条件数の違いで重みが偏らないようにするため）。
- 2 つのシステムの比較は、同じ件で差を取る**対応ありの差**（`paired difference`）を見てください。区間が重なっていても、対応ありの差では有意に分かれることがあります。
  `*` は区間が 0 を含まないことを示します。`compare_hush.py` は nbvoice − Hush と nbvoice − 未処理 を自動で出します。
  `nbvoice.evaluate` では `--diff 1,0`（`--enhancer` の 2 番目 − 1 番目）のように指定します。

## 4. 日本語データ

日本語コーパスは、ライセンスを一次情報で確認できたものから追加します（`docs/licenses.md` を参照）。
追加するときは同じ `speech` 形式のマニフェストを作り、`--append` で既存のマニフェストに足してください。
