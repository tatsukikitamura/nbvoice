# 参照したコード・データのライセンス

確認日 2026-12-15。「確認方法」の列は、どの一次情報を見たかを示します。

## コード・モデル

| 対象 | ライセンス | 確認方法 | 本プロジェクトでの扱い |
|---|---|---|---|
| GTCRN | MIT, (c) 2024 Rong Xiaobin | GitHub の LICENSE を取得 | アーキテクチャを参考に自前で実装。NOTICE に記載 |
| UL-UNAS | MIT, (c) 2026 Xiaobin Rong | GitHub の LICENSE を取得 | 未使用（将来の部品候補） |
| Hush（コード） | Apache-2.0 | GitHub pulp-vision/Hush の LICENSE を取得 | 比較のため実行時に import するだけ。同梱しない |
| Hush（重み） | Apache-2.0 | HF weya-ai/hush の LICENSE とモデルカードのメタデータ | 比較用にダウンロードするだけ。同梱しない |
| Hush のストリーミング用ライブラリ（native/weya_nc_build） | weya_nc クレートは Cargo.toml で MIT、同梱の deep_filter v0.5.3 は MIT / Apache-2.0（リポジトリ全体は Apache-2.0） | Cargo.toml と vendor/deep_filter の LICENSE-MIT・LICENSE-APACHE | 速度比較のため手元でビルドして実行するだけ。同梱しない（scripts/bench_hush_stream.sh） |
| DeepFilterLib (libdf) | MIT / Apache-2.0 | DeepFilterNet リポジトリの LICENSE-MIT と LICENSE-APACHE | Hush の実行に使う（任意の依存） |
| pesq (python-pesq) | ラッパーは MIT。中身は ITU-T P.862 リファレンスコード | GitHub の LICENSE と、パッケージ内 C ソースの IPR 通知 | **評価専用の任意依存**。P.862 のコードには商用利用の制限がある（結果の外部商用利用には Psytechnics と OPTICOM の許可が必要）。同梱しない |
| pystoi | MIT | pip のメタデータ | 評価専用の任意依存 |
| audioop-lts | PSF（CPython の audioop を移植したもの） | — | テストで G.711 の照合に使うだけ |
| DNS Challenge（コード） | MIT（ドキュメントは CC BY 4.0） | GitHub の README と LICENSE | ダウンロード手順の参考 |
| ONNX Runtime 1.31.1 | MIT, (c) Microsoft | 公式リリースの tgz に入っている LICENSE | Rust ランタイムの既定バックエンドが実行時に読み込む。同梱しない（scripts/fetch_onnxruntime.sh で取得） |
| ort / ort-sys 2.0.0-rc.15 | MIT OR Apache-2.0 | crates.io のメタデータ（cargo metadata） | Rust ランタイムの依存 |
| tract-onnx 0.23 | MIT OR Apache-2.0 | crates.io のメタデータ | Rust ランタイムの任意のバックエンド |
| realfft 3.5 / rustfft 6.4 / hound 3.5 / anyhow 1 | MIT / MIT OR Apache-2.0 / Apache-2.0 / MIT OR Apache-2.0 | crates.io のメタデータ | Rust ランタイムの依存。推移的な依存を含む 129 クレートはすべて寛容なライセンス（詳細は rust/README.md） |

## データ

| データ | ライセンス | 確認方法 | 用途案 |
|---|---|---|---|
| LibriSpeech (SLR12) | CC BY 4.0 | openslr.org/12 | 主話者・競合話者（話者を分ける） |
| LibriTTS (SLR60) | CC BY 4.0 | openslr.org/60 | 競合話者 |
| MUSAN (SLR17) | CC BY 4.0（ページの表記） | openslr.org/17 | 評価用の雑音候補 |
| RIR (SLR28; SLR26 はその simulated_rirs と同一ファイル) | Apache-2.0 | openslr.org/26, /28、ファイルを比較 | 残響（SLR28 のみ取得） |
| DNS5 雑音 noise_fullband: AudioSet / Freesound（取得元は DNS4 のホスト。DNS5 側との同一性は未確認） | CC BY 4.0 / CC0 | DNS-Challenge の README と download-dns-challenge-5-noise-ir.sh（アーカイブは audioset_000〜006 と freesound_000〜001 のみ） | 学習・検証用の雑音 |
| DEMAND（DNS の README に記載） | **CC BY-SA 3.0** | DNS-Challenge の README | DNS5 の noise_fullband アーカイブには含まれない。使わない |
| SLR28 RIRS_NOISES（点音源雑音を含む） | Apache-2.0 | openslr.org/28 | RIR。点音源雑音は開発環境での動作確認と、小さな比較実験のテスト用雑音にだけ使う |
| DNS 音声: LibriVox / VCTK / VoxCeleb2 / CREMA-D / PTDB-TUG | PD / ODC-By / CC BY 4.0 / ODC DbCL / ODbL | DNS-Challenge の README | 主話者の追加候補 |
| DNS 多言語音声（仏独伊露西） | **README に記載なし** | DNS-Challenge の README | 確認できるまで使わない |
| ESC-50 | CC BY-NC 3.0 | Hush の DATASETS.md に記載 | **使わない**（非商用ライセンス） |
| ReazonSpeech | CDLA-Sharing-1.0（HF のデータセットカード） | HF のカード（gated） | **保留**。カードに「日本の著作権法 30 条の 4 の目的に限って使う」とあり、商用で使えるモデルを Apache-2.0 で配る用途に合うかは法務の判断が必要。CDLA の本文は未確認 |
| FLEURS（ja_jp） | CC BY 4.0（HF の README の YAML） | HF の README | 候補。読み上げ音声。日本語分の時間数は未確認 |
| YODAS（ja） | カードは CC BY 4.0、README には「元の動画は CC BY 3.0」とあり食い違う | HF のカードと README | **保留**。動画ごとの CC の種類（NC/ND を除いているか）が不明 |
| JVS / JSUT / Common Voice 日本語 | **未確認** | 配布元（sites.google.com、commonvoice.mozilla.org）にこの環境から接続できなかった | 確認できるまで使わない |

## 学習済み重みについて

CC BY 系のデータで学習した重みを公開するときは、MODEL_CARD に使ったデータの名前・ライセンス・出典を書きます。
重みが元データの「派生物」に当たるかどうかは法的にはっきりしないため、表示を残す方針です。
