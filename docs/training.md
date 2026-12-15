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

> **未検証の点:** DNS5 雑音の配布元（`dnschallengepublic.blob.core.windows.net`）には、このリポジトリを作った環境から接続できませんでした。
> URL は Microsoft の公式スクリプトから写したもので、ここでは試していません。

## 2. 学習

```bash
python -m nbvoice.train --config configs/train/default.yaml --out runs/base_v1
```

- `configs/train/default.yaml`: `base`（213K パラメータ）、30 万ステップ、バッチ 32、lr 1e-3、cosine。
- 競合話者を入れる割合は `configs/data/production.yaml` の `p_interferer` で変えられます（初期値 0.6）。
- 検証は 5,000 ステップごとです。検証損失が最良のときに `best.ckpt` を保存します。ログは `log.jsonl` に出ます。

> 30 万ステップは出発点として置いた値で、実測に基づくものではありません。収束の様子を見て調整してください。

## 3. 書き出しと評価

```bash
python -m nbvoice.export_onnx --ckpt runs/base_v1/best.ckpt --out runs/base_v1/model.onnx
bash scripts/setup_hush.sh external/hush          # 初回のみ。pip install DeepFilterLib も必要
python scripts/compare_hush.py --testset data/testset --onnx runs/base_v1/model.onnx \
    --ckpt runs/base_v1/best.ckpt --hush-dir external/hush --out results/compare_base_v1.json
```

`results/compare_base_v1.md` に、パラメータ数・ファイルサイズ・RTF と、条件ごとの PESQ-NB / STOI / SI-SDR が出ます。
RTF は CPU を占有した状態で測らないと正しい値になりません。学習と同時に走らせないでください。

## 4. 日本語データ

日本語コーパスは、ライセンスを一次情報で確認できたものから追加します（`docs/licenses.md` を参照）。
追加するときは同じ `speech` 形式のマニフェストを作り、`--append` で既存のマニフェストに足してください。
