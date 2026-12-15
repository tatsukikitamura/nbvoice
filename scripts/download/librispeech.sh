#!/usr/bin/env bash
# LibriSpeech (OpenSLR 12) — CC BY 4.0 — https://www.openslr.org/12
# Sizes (compressed): dev-clean 338 MB, test-clean 347 MB, train-clean-100 6.4 GB, train-clean-360 23 GB
# Usage: scripts/download/librispeech.sh DEST [subset ...]
#   default subsets: dev-clean test-clean train-clean-100 train-clean-360
source "$(dirname "$0")/_common.sh"
DEST=${1:-data/raw/librispeech}; shift || true
SUBSETS=${*:-dev-clean test-clean train-clean-100 train-clean-360}
for s in $SUBSETS; do
  [ -d "$DEST/LibriSpeech/$s" ] && { echo "skip $s (exists)"; continue; }
  fetch_targz "https://www.openslr.org/resources/12/$s.tar.gz" "$DEST"
done
