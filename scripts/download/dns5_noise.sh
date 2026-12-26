#!/usr/bin/env bash
# DNS Challenge noise_fullband (AudioSet clips: CC BY 4.0, Freesound clips: CC0, per the DNS-Challenge README).
#   ~39 GB compressed, 58 GB unpacked.
# The default URL is the one in Microsoft's download-dns-challenge-4.sh: the DNS4 and DNS5 scripts list the
# same nine noise_fullband archives. All nine were reachable on 2026-12-26; whether the DNS5 copies are
# byte-identical was not checked. For the DNS5 host, set
#   DNS_NOISE_URL=https://dnschallengepublic.blob.core.windows.net/dns5archive/V5_training_dataset/noise_fullband
# Usage: scripts/download/dns5_noise.sh [DEST] [archive ...]     e.g. ... data/raw/dns5_noise freesound_000 audioset_000
set -euo pipefail
DEST=${1:-data/raw/dns5_noise}; shift || true
URL=${DNS_NOISE_URL:-https://dns4public.blob.core.windows.net/dns4archive/datasets_fullband/noise_fullband}
ARCHIVES=${*:-audioset_000 audioset_001 audioset_002 audioset_003 audioset_004 audioset_005 audioset_006 freesound_000 freesound_001}
mkdir -p "$DEST"
for b in $ARCHIVES; do
  f=datasets_fullband.noise_fullband.$b.tar.bz2
  [ -f "$DEST/.done_$b" ] && continue
  echo "downloading $f"
  curl -fL --retry 5 "$URL/$f" | tar -C "$DEST" -xjf -
  touch "$DEST/.done_$b"
done
