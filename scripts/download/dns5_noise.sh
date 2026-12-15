#!/usr/bin/env bash
# DNS Challenge 5 (ICASSP 2023) noise, from microsoft/DNS-Challenge download-dns-challenge-5-noise-ir.sh
#   AudioSet clips: CC BY 4.0, Freesound clips: CC0 (per the DNS-Challenge README). ~39 GB compressed, 58 GB unpacked.
# The host (dnschallengepublic.blob.core.windows.net) was not reachable from the environment
# this script was written in, so the URLs below are copied from Microsoft's script, not tested here.
set -euo pipefail
DEST=${1:-data/raw/dns5_noise}
URL=https://dnschallengepublic.blob.core.windows.net/dns5archive/V5_training_dataset
mkdir -p "$DEST"
for b in audioset_000 audioset_001 audioset_002 audioset_003 audioset_004 audioset_005 audioset_006 freesound_000 freesound_001; do
  f=datasets_fullband.noise_fullband.$b.tar.bz2
  [ -f "$DEST/.done_$b" ] && continue
  echo "downloading $f"
  curl -fL --retry 5 "$URL/noise_fullband/$f" | tar -C "$DEST" -xjf -
  touch "$DEST/.done_$b"
done
