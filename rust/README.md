# nbvoice Rust ランタイム

`python -m nbvoice.export_onnx` で書き出した ONNX モデルを、8 kHz・10 ms（80 サンプル）単位のストリーミングで動かす推論部です。
STFT（n_fft 160、hop 80、sqrt-Hann）と G.711 μ-law も Rust で実装しています。出力の遅延は 80 サンプル（アルゴリズム遅延は 20 ms）です。

## バックエンド

| feature | 中身 | 既定 | 備考 |
|---|---|---|---|
| `ort` | ONNX Runtime（C ライブラリを実行時に `ORT_DYLIB_PATH` から読み込む） | ✔ | tract より 1 フレームあたり約 1.4〜1.5 倍速い（実測は docs/results.md） |
| `tract` | tract-onnx（Rust だけで動き、ネイティブライブラリは要らない） | | 遅いが依存が少ない |

どちらも Python の onnxruntime と出力が一致することをテストで確かめています（最大絶対誤差 < 1e-4）。

## ビルドと実行

```bash
# ONNX Runtime を取得する（公式リリース、MIT License）
bash scripts/fetch_onnxruntime.sh            # リポジトリのルートで実行
export ORT_DYLIB_PATH=$PWD/external/onnxruntime/lib/libonnxruntime.so

cd rust
cargo build --release                         # ort のみ
cargo build --release --features tract        # ort と tract の両方
cargo build --release --no-default-features --features tract   # tract のみ

# wav（8 kHz mono int16）または生の μ-law（.ulaw / .pcmu）を入出力
target/release/nbvoice-enhance --model ../runs/xxx/model.onnx --input in.wav --output out.wav
target/release/nbvoice-enhance --model model.onnx --input in.ulaw --output out.ulaw --align
# 速度を測る（10 秒分のフレームを 1 つずつ処理）
target/release/nbvoice-enhance --model model.onnx --bench 10 --backend ort
```

`--align` を付けると、出力の 80 サンプル遅延を取り除いて入力と時刻を揃えます（ファイル処理向け）。

## ライブラリとして使う

```rust
use nbvoice::{model::Backend, Enhancer, HOP};
let mut enh = Enhancer::from_onnx("model.onnx", Backend::Ort)?;
let mut out = [0.0f32; HOP];
enh.process_frame(&frame_80_samples, &mut out)?;   // 10 ms ごとに呼ぶ
```

## テスト

```bash
python scripts/make_rust_fixtures.py          # tests/data を作り直すとき（ルートで実行）
cd rust
ORT_DYLIB_PATH=... cargo test --release --features tract
```

パリティテストは、学習時のまま書き出したモデル（`tiny_random.onnx`）と、推論用の変換（GRU の統合と SFE の畳み込み化）をかけて書き出したモデル（`tiny_random_fused.onnx`、既定の書き出し方）の両方で行います。
`ORT_DYLIB_PATH` を設定しないと、ort のパリティテストは「skipped」と表示して何もせずに終わります。

複数のモデル（通話ごとのセッションなど）を 1 つのプロセスで読み込めます。ONNX Runtime の Environment はプロセス全体で 1 つを共有します。

## 依存ライブラリのライセンス

| ライブラリ | ライセンス |
|---|---|
| ort / ort-sys 2.0.0-rc.15 | MIT OR Apache-2.0 |
| ONNX Runtime 1.31.1（実行時に読み込む。同梱しない） | MIT |
| tract-onnx 0.23 | MIT OR Apache-2.0 |
| realfft 3.5 | MIT |
| rustfft 6.4 | MIT OR Apache-2.0 |
| hound 3.5 | Apache-2.0 |
| anyhow 1 | MIT OR Apache-2.0 |

推移的な依存も含めた全 129 クレートが MIT・Apache-2.0・BSD・ISC・Zlib・Unlicense などの寛容なライセンスで、選べる候補に寛容なライセンスがないものはありませんでした（`cargo metadata` で確認、2026-12-15）。
