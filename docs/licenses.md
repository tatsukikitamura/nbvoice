# 参照したコード・データのライセンス

確認日 2026-12-15。「確認方法」の列は、どの一次情報を見たかを示します。

## コード・モデル

| 対象 | ライセンス | 確認方法 | 本プロジェクトでの扱い |
|---|---|---|---|
| GTCRN | MIT, (c) 2024 Rong Xiaobin | GitHub の LICENSE を取得 | アーキテクチャを参考に自前で実装。NOTICE に記載 |
| UL-UNAS | MIT, (c) 2026 Xiaobin Rong | GitHub の LICENSE を取得 | 未使用（将来の部品候補） |
| Hush（コード） | Apache-2.0 | GitHub pulp-vision/Hush の LICENSE を取得 | 比較のため実行時に import するだけ。同梱しない |
| Hush（重み） | Apache-2.0 | HF weya-ai/hush の LICENSE とモデルカードのメタデータ | 比較用にダウンロードするだけ。同梱しない |
| DeepFilterLib (libdf) | MIT / Apache-2.0 | DeepFilterNet リポジトリの LICENSE-MIT と LICENSE-APACHE | Hush の実行に使う（任意の依存） |
| pesq (python-pesq) | ラッパーは MIT。中身は ITU-T P.862 リファレンスコード | GitHub の LICENSE と、パッケージ内 C ソースの IPR 通知 | **評価専用の任意依存**。P.862 のコードには商用利用の制限がある（結果の外部商用利用には Psytechnics と OPTICOM の許可が必要）。同梱しない |
| pystoi | MIT | pip のメタデータ | 評価専用の任意依存 |
| audioop-lts | PSF（CPython の audioop を移植したもの） | — | テストで G.711 の照合に使うだけ |
| DNS Challenge（コード） | MIT（ドキュメントは CC BY 4.0） | GitHub の README と LICENSE | ダウンロード手順の参考 |

## データ

| データ | ライセンス | 確認方法 | 用途案 |
|---|---|---|---|
| LibriSpeech (SLR12) | CC BY 4.0 | openslr.org/12 | 主話者・競合話者（話者を分ける） |
| LibriTTS (SLR60) | CC BY 4.0 | openslr.org/60 | 競合話者 |
| MUSAN (SLR17) | CC BY 4.0（ページの表記） | openslr.org/17 | 評価用の雑音候補 |
| RIR (SLR26, SLR28) | Apache-2.0 | openslr.org/26, /28 | 残響 |
| DNS 雑音: AudioSet / Freesound / DEMAND | CC BY 4.0 / CC0 / **CC BY-SA 3.0** | DNS-Challenge の README | 学習雑音。DEMAND は継承条件付きのため、学習から外すことを推奨 |
| DNS 音声: LibriVox / VCTK / VoxCeleb2 / CREMA-D / PTDB-TUG | PD / ODC-By / CC BY 4.0 / ODC DbCL / ODbL | DNS-Challenge の README | 主話者の追加候補 |
| DNS 多言語音声（仏独伊露西） | **README に記載なし** | DNS-Challenge の README | 確認できるまで使わない |
| ESC-50 | CC BY-NC 3.0 | Hush の DATASETS.md に記載 | **使わない**（非商用ライセンス） |
| 日本語コーパス | 未確認 | — | 段階3で調べる |

## 学習済み重みについて

CC BY 系のデータで学習した重みを公開するときは、MODEL_CARD に使ったデータの名前・ライセンス・出典を書きます。
重みが元データの「派生物」に当たるかどうかは法的にはっきりしないため、表示を残す方針です。
