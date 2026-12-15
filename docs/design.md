# 設計（v0、2026-12-15 承認）: 電話音声向け 軽量リアルタイム音声強調

> 段階1で提示し、承認された設計です。実装との差分は次のとおりです。
> - 周波数圧縮は 81 → 48（低域 32 bin 線形 + ERB 16 帯域）。案では 81 → 56 と書いていた
> - `base` は channels 48・DPGRNN 隠れ次元 96 で 213,366 パラメータ（実測）
> - `base+ulunas`（UL-UNAS の部品に差し替えた版）はまだ実装していない
> - G.711 の符号化は Sun 系の参照実装（audioop と同一）に合わせた
> 承認時の決定: Hush は weya-ai/hush、学習時の SIR は 5〜20 dB、主話者の正解は直接音 + 初期反射 50 ms、
> パケットロスは入力側で補間して正解はクリーン音声、主な対象は日本語の通話、名前は nbvoice でローカルの git に置く。

---

## 0. 調査で分かったこと（2026-12-15 時点、一次情報を確認）

### 0.1 比較対象 Hush
- 指定URL `huggingface.co/Aliados/hush` は HF API が `Invalid username or password` を返しました（非公開・削除・名前変更のいずれか）。
- 同名で仕様が一致するのは **`weya-ai/hush`**（GitHub: `pulp-vision/Hush`）。こちらを比較対象と想定しています（要確認）。
  - ライセンス: Apache-2.0（HF・GitHub とも LICENSE を確認）
  - 構成: **DeepFilterNet3 ベース**。ERB 32帯域 + DF 64bin（order 5）、SqueezedGRU 256次元
  - 16kHz、FFT 320 / hop 160（10ms）、先読み 0、パラメータ約1.8M、8MB（いずれもモデルカードの自己申告値）
  - 学習: 60% のサンプルに競合話者、**SIR 12〜24dB（背景話者は常に主話者より小さい）**
  - 推論には `DeepFilterLib`（libdf, MIT/Apache-2.0 デュアル）と GitHub 側の Python コードが必要
  - モデルカードの学習データ表には ESC-50（CC BY-NC 3.0）が含まれる

### 0.2 土台候補（すべて README / LICENSE / ソースを確認）
| 候補 | ライセンス | パラメータ | 演算量 | 元のfs / STFT | ストリーミング実装 |
|---|---|---|---|---|---|
| GTCRN | MIT | 23.7K（ERB重み込み 48.2K） | 33.0〜39.6 MMACs/s | 16k / 512・256 | あり（stream/）, sherpa-onnx 対応 |
| UL-UNAS | MIT | README・コードとも数値なし（**未確認**） | 同左 | 16k / 512・256 | あり（ulunas_onnx/, 2026-02 追加） |
| DeepFilterNet3（Hush の土台） | MIT / Apache-2.0 | 約1.8M（Hush） | — | 48k（Hush は16k） | あり |

GTCRN の公称値（VCTK-DEMAND, 16k）: PESQ 2.87 / STOI 0.940 / SI-SNR 18.83（DeepFilterNet 1.80M の 2.81 / 0.942 / 16.63 と同等以上）。

### 0.3 データのライセンス（一次情報で確認したもの）
| データ | ライセンス | 用途案 |
|---|---|---|
| LibriSpeech (SLR12) | CC BY 4.0 | 主話者・競合話者（話者を分離） |
| LibriTTS (SLR60) | CC BY 4.0 | 競合話者プール |
| MUSAN (SLR17) | CC BY 4.0 | 雑音・バブル（評価用候補） |
| RIR (SLR26 / SLR28) | Apache-2.0 | 残響 |
| DNS Challenge コード | MIT | ダウンロードスクリプト参照 |
| DNS Challenge 雑音 | AudioSet: CC BY 4.0 / Freesound: CC0 / DEMAND: CC BY-SA 3.0 | 学習雑音 |
| DNS Challenge 音声 | LibriVox: PD, VCTK: ODC-By, VoxCeleb2: CC BY 4.0, CREMA-D: ODC DbCL, PTDB-TUG: ODbL | 主話者の追加 |
| DNS の多言語音声（仏独伊露西） | **README に記載なし（未確認）** | 確認できるまで使わない |

- DNS5 は全部で約 1TB（clean 827G、noise 58G、IR 5.9G）。8kHz 用途ならフルセットは不要と考えます（§4.3）。
- 学習済み重みは CC BY 系のデータから作るので、MODEL_CARD にデータの出典と表記を残します。
- ESC-50（NC）と DEMAND（SA）は学習には使わない方針です。DEMAND は評価に使うだけで再配布しません。

### 0.4 この作業環境
- CPU 4コア、RAM 15GB、**GPUなし**。torch は未インストール（PyPI から入れられます）。
- 段階2（小さな合成データでの通し確認）はここで実行できます。本番学習（数百時間）には GPU マシンが必要です。

---

## 1. 信号処理の基本パラメータ

| 項目 | 値 | 理由 |
|---|---|---|
| fs | 8000 Hz（入出力ともリサンプルなし） | 要件 |
| フレーム（hop） | 80 サンプル = 10ms | 要件 |
| 窓長 / FFT | 160 = 20ms、sqrt-Hann、81 bin（50Hz 刻み） | OLA で完全再構成。**アルゴリズム遅延 = 窓長 = 20ms** |
| 先読み | 0（全層因果、テストで検証） | 要件 |
| 周波数圧縮 | 81 bin → 低域線形 + 高域 ERB 帯域にまとめる（例 81→56）。設定で無効化できる | 16k の GTCRN（257→129）に相当する処理。演算量を削れる |

遅延を 20ms 未満にしたい場合は、非対称窓（解析窓は長く、合成窓は短く）を後から追加できる設計にします。

## 2. モデル: GTCRN を土台に 8kHz 用に作り直す

**選定（案）: GTCRN の骨格を土台にし、UL-UNAS の部品を選べる形で取り込む。コードは自前で書く。**

理由:
1. 23.7K パラメータで DeepFilterNet と同等の公称値。500K の予算に対して余裕が大きく、容量を「競合話者の抑圧」に使える。
2. MIT ライセンスで Apache-2.0 と両立する。部品を移植するときは NOTICE に著作権表示を残す。
3. ストリーミング実装と ONNX 化の実績がある（sherpa-onnx）。
4. GTCRN そのまま（約24K）では、話者を区別する容量が足りないと予想しています。主役話者の追跡は時間方向の GRU の記憶に頼るためです。そこで幅と深さを設定で変えられるようにします。

| 構成 | 狙いのパラメータ数 | 内容 |
|---|---|---|
| `tiny` | 約50K | GTCRN をほぼそのまま 8k 化（下限の確認用） |
| `base` | 約200〜300K | チャネル幅・DPGRNN の隠れ次元を拡大。時間方向 GRU を大きめに |
| `base+ulunas` | 同程度 | cTFA（因果時間周波数アテンション）・AffinePReLU に差し替え |

※ パラメータ数・MACs は段階2で実測して報告します（ここに書いた数字は目標で、測った値ではありません）。

- 出力: 複素比マスク（CRM）。コーデックで劣化した狭帯域音声では位相も PESQ に効くため。
- 補助ヘッド（学習時のみ、推論では使わない）: 背景話者マスクを予測させる。Hush と同じ考え方で、設定で ON/OFF。
- ストリーミング: 畳み込みのキャッシュと GRU の状態を明示的な入出力にする。ONNX は「1フレームのスペクトル + 状態 → マスク + 新しい状態」の形。STFT/iSTFT は ONNX の外の DSP 側（numpy）で行う。

## 3. 「主役話者」の暗黙的な判定
話者登録は使いません。学習データの作り方で「大きく近い声 = 主役」を教えます。
- 競合話者は主話者より常に小さくする（SIR 下限 > 0dB）
- 競合話者には**より強い残響（遠い声）**、主話者は無響〜弱い残響にする → 「近さ」の手がかりになる
- 正解は「主話者だけの、帯域制限したクリーン音声」

## 4. 学習データパイプライン（オンザフライ）

```
主話者 s ─(弱RIR, 確率p)─┐
競合話者 b ─(強RIR)─ SIR ─┼─ 加算 ─ 8k化 ─ BPF 300-3400 ─ μ-law 符号化/復号 ─ パケットロス(+PLC) ─→ 入力
雑音 n ───────── SNR ───┘
正解: s（同じ 8k 化 + BPF、コーデックとロスはなし）
```
- 競合話者を入れる割合: `p_interferer`（初期値 0.6）。SIR・SNR の範囲、残響の確率もすべて YAML で設定。
- 16k/48k の素材は高品質なポリフェーズフィルタで 8k に落とす（学習データ作成時のみ。モデルの入出力ではリサンプルしない）。
- μ-law: ITU-T G.711 の仕様から自前実装（外部コードは使わない）。
- パケットロス: 10ms または 20ms 単位、ランダム / Gilbert-Elliott（バースト）。補間方式は「ゼロ埋め / 直前フレーム繰り返し / 簡易ピッチ繰り返し」から選ぶ。
- 帯域制限は確率的に（BPF の端を少しランダムに）して、特定のフィルタへの過学習を避ける。

### 4.3 本番データ（ダウンロードスクリプトを用意）
- 主話者・競合話者: LibriSpeech train-clean-100/360（約30GB）+ LibriTTS。話者は train / val / test と主話者 / 競合話者で分離する
- 雑音: DNS5 noise_fullband（58G）
- 残響: SLR26 / SLR28
- DNS の clean（827G）は任意。`read_speech` だけ取るなど部分的なダウンロードにも対応

## 5. 評価

テスト条件（すべて 8k、話者・雑音とも学習と重ならないもの）:
| 条件 | 内容 |
|---|---|
| A 雑音のみ | SNR {0, 5, 10, 15} dB |
| B 競合話者あり | 雑音 + 競合話者、SIR {5, 10, 15} dB |
| C コーデック劣化あり | A/B に BPF + μ-law + パケットロス {0, 5, 10}% |

- 指標: PESQ（P.862 狭帯域モード）、STOI、SI-SDR、RTF（1スレッド、10ms フレーム逐次）、パラメータ数、モデルサイズ（ONNX ファイルのバイト数）
- 未計測の項目は表に「未計測」と書きます。
- Hush との比較: 8k →（ポリフェーズ）16k → Hush → 8k。同じテストセット・同じ指標で測る。Hush の RTF には前後のリサンプル時間を含めた値と含めない値の両方を載せる。
- 公平性の注意: Hush は LibriSpeech の train 分割と DNS 雑音で学習しています。テストは LibriSpeech test-clean と MUSAN/DEMAND 雑音にして重複を避けます。
- `pesq` パッケージ（ITU のリファレンスコードを含む）は評価専用の任意依存にし、配布物には含めません。ライセンスは段階2で確認して報告します。

## 6. リポジトリ構成（案）

```
nbvoice/
├── LICENSE                  # Apache-2.0
├── NOTICE                   # GTCRN/UL-UNAS (MIT) 由来部分の表示
├── README.md
├── pyproject.toml           # 依存: torch, numpy, scipy, soundfile, onnx, onnxruntime / [eval]: pesq, pystoi
├── configs/
│   ├── model/{tiny,base,base_ulunas}.yaml
│   ├── data/{synthetic,production}.yaml
│   └── train/{smoke,default}.yaml
├── src/nbvoice/
│   ├── dsp/        stft.py (streaming STFT/iSTFT), erb.py, g711.py, filters.py, packet_loss.py, resample.py
│   ├── data/       mixer.py (オンザフライ混合), datasets.py, synthetic.py (合成音声生成), manifest.py
│   ├── models/     blocks.py, gtcrn8k.py, heads.py, streaming.py (状態つき1フレーム版)
│   ├── losses.py   SI-SDR + 圧縮複素スペクトル損失（マルチ解像度）+ 補助マスク損失
│   ├── train.py
│   ├── evaluate.py metrics.py
│   ├── export_onnx.py
│   └── infer_stream.py   onnxruntime で 10ms ずつ処理（wav / μ-law 生データの入出力）
├── scripts/
│   ├── download/{librispeech,libritts,dns5_noise,rirs,musan}.sh   # ライセンス表示つき
│   ├── prepare_manifests.py
│   ├── make_testset.py
│   └── compare_hush.py
├── tests/          test_stft_roundtrip, test_g711, test_causality, test_streaming_equivalence,
│                   test_onnx_parity, test_mixer, test_metrics, test_latency
└── docs/
    ├── model_selection.md    # 候補比較と選定理由（短く）
    ├── licenses.md           # 参照コード・データのライセンス一覧
    ├── design.md
    └── results.md            # 実測値のみ
```

テストで保証すること（抜粋）:
- STFT→iSTFT の完全再構成、遅延がちょうど 160 サンプルであること
- 因果性: 時刻 t 以降の入力を変えても t 以前の出力が変わらない
- 全系列一括の推論と 10ms 逐次ストリーミング推論の出力が一致すること（PyTorch と ONNX の両方）
- G.711 μ-law が仕様の量子化テーブルと一致すること

## 7. 段階2で何を「動いた」とするか
1. 合成音声（調波 + フォルマント + 振幅変調の擬似音声）、合成雑音、合成競合話者で数分ぶんのデータを作る
2. `tiny` / `base` を CPU で数百ステップ学習し、損失が下がることを確認する
3. 評価スクリプトで A/B/C 条件の指標を出す（合成データなので数値の絶対値に意味はないことを明記）
4. ONNX を出力し、ストリーミング推論が PyTorch と一致することと RTF を確認する
5. pytest の結果をすべて表示する
