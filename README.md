# nbvoice

8 kHz・モノラルの電話音声（G.711）向けの、軽量なリアルタイム音声強調モデルです。
雑音と背景の話し声を消し、メインの話者（一番大きく近い声）だけを残します。

- 入出力は 8 kHz のまま（モデルの中ではリサンプリングしない）
- 完全因果。10 ms（80 サンプル）単位のストリーミング処理で、**アルゴリズム遅延は 20 ms**
- STFT / iSTFT は DSP 側で行い、NN（GTCRN 系、自前実装）はマスク推定だけ
- `tiny` 21,206 パラメータ / `base` 213,366 パラメータ（推論時、実測）
- ONNX（1 フレーム + 状態 → 1 フレーム + 新しい状態）で CPU 推論
- Apache-2.0

> **状態: 開発初期。** ここまでの学習は合成データだけです。実音声での性能はまだ測っていません。
> 実測値は [docs/results.md](docs/results.md) にあります。

## インストール

```bash
pip install -e ".[train,eval,dev]"     # 学習・評価・テスト
pip install -e ".[hush]"               # Hush との比較を動かす場合（DeepFilterLib）
```

## 使い方

```bash
# 学習（合成データでの動作確認用）
python -m nbvoice.train --config configs/train/smoke_base.yaml --out runs/smoke_base

# ONNX 出力（PyTorch との一致もここで確認）
python -m nbvoice.export_onnx --ckpt runs/smoke_base/best.ckpt --out runs/smoke_base/model.onnx

# ストリーミング推論（wav または生の μ-law .ulaw）
python -m nbvoice.infer_stream --model runs/smoke_base/model.onnx --input call.wav --output clean.wav

# テストセット作成と評価
python scripts/make_testset.py --data configs/data/synthetic.yaml --out data/testset_synth --n 10
python -m nbvoice.evaluate --testset data/testset_synth --enhancer noisy --enhancer onnx:runs/smoke_base/model.onnx \
    --diff 1,0 --out results/synth.json        # 95 % 信頼区間と、対応ありの差（2 番目 − 1 番目）も出す

# dev セット（val 分割）でチェックポイントを選ぶ学習
python scripts/make_testset.py --data configs/data/synthetic.yaml --out data/devset_synth --n 4 --split val --seed 7
python -m nbvoice.train --config configs/train/smoke.yaml --out runs/smoke_dev --dev data/devset_synth

# Hush との比較（8k -> 16k -> Hush -> 8k）
bash scripts/setup_hush.sh external/hush
python scripts/compare_hush.py --testset data/testset_synth --onnx runs/smoke_base/model.onnx \
    --ckpt runs/smoke_base/best.ckpt --hush-dir external/hush --out results/compare_synth.json

# テスト
python -m pytest -q
```

### Rust 推論部

`rust/` に 10 ms ストリーミングの推論ランタイム（STFT・G.711 込み）があります。既定のバックエンドは ONNX Runtime（`ort`）で、Rust だけで動く `tract` も選べます。
ビルド方法と使い方は [rust/README.md](rust/README.md) を見てください。

```bash
bash scripts/fetch_onnxruntime.sh && export ORT_DYLIB_PATH=$PWD/external/onnxruntime/lib/libonnxruntime.so
cd rust && cargo build --release
target/release/nbvoice-enhance --model ../runs/smoke_base/model.onnx --input call.wav --output clean.wav
```

## 構成

```
src/nbvoice/dsp/      STFT（ストリーミング版あり）, ERB 帯域圧縮, G.711 μ-law, 帯域制限, パケットロス, リサンプル
src/nbvoice/data/     合成音源, ファイル音源, オンザフライ混合（雑音 + 競合話者 + 電話劣化）
src/nbvoice/models/   GTCRN-8k（状態を明示的に受け渡すストリーミング対応版）
src/nbvoice/          train / evaluate / export_onnx / infer_stream / metrics / testset
scripts/              テストセット作成, Hush 比較, データ取得
configs/              model / data / train の YAML
docs/                 設計, 土台モデルの選定, ライセンス, 結果
rust/                 Rust の推論ランタイム（ONNX Runtime / tract）
```

## 学習データの作り方

主話者 + 競合話者（割合は `p_interferer`、初期値 0.6。SIR 5〜20 dB で常に主話者より小さく、残響も強め）
+ 雑音（SNR −5〜25 dB）をオンザフライで混ぜます。そのあと 8 kHz 化、300〜3400 Hz 付近の帯域制限、
G.711 μ-law の符号化と復号、ランダムなパケットロス（Gilbert-Elliott モデル + 簡易補間）をかけます。
正解は「主話者の直接音と初期反射（50 ms）だけ」を同じ帯域制限に通したものです。
詳しくは `src/nbvoice/data/mixer.py` と `configs/data/production.yaml` を見てください。

## ライセンス

Apache-2.0。参照したコードとデータのライセンスは [docs/licenses.md](docs/licenses.md)、表示は [NOTICE](NOTICE) にあります。
評価に使う `pesq` は ITU-T P.862 のコードを含み、商用利用に制限があります。そのため任意の依存にしていて、同梱はしていません。
