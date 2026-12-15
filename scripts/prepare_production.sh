#!/usr/bin/env bash
# Download everything and build manifests + the fixed test set for production training.
# Disk: ~110 GB of downloads/unpacked audio (LibriSpeech ~60 GB, DNS5 noise ~58 GB unpacked,
#       MUSAN ~11 GB, RIRs ~3.6 GB). Run from the repository root.
set -euo pipefail
RAW=${RAW:-data/raw}
MAN=${MAN:-data/manifests}

scripts/download/librispeech.sh "$RAW/librispeech"
scripts/download/rirs.sh "$RAW"
scripts/download/dns5_noise.sh "$RAW/dns5_noise"
scripts/download/musan.sh "$RAW/musan"

rm -f "$MAN"/*.jsonl
LS="$RAW/librispeech/LibriSpeech"
# speech: speakers never cross splits or roles (primary / interferer)
python scripts/prepare_manifests.py speech --root "$LS" --subsets train-clean-100 train-clean-360 --splits train:1 --out "$MAN"
python scripts/prepare_manifests.py speech --root "$LS" --subsets dev-clean  --splits val:1  --out "$MAN" --append
python scripts/prepare_manifests.py speech --root "$LS" --subsets test-clean --splits test:1 --out "$MAN" --append
# noise: DNS5 (train/val); MUSAN noise only for test, so test noise is a different source
python scripts/prepare_manifests.py files --name noise --root "$RAW/dns5_noise" --pattern "**/*.wav" \
    --min-seconds 1 --splits train:0.98,val:0.02 --out "$MAN"
python scripts/prepare_manifests.py files --name noise --root "$RAW/musan/musan/noise" --pattern "**/*.wav" \
    --min-seconds 1 --splits test:1 --out "$MAN" --append
# RIRs (SLR28): simulated ones split by room, real ones by file; isotropic noise recordings excluded
python scripts/prepare_manifests.py files --name rir --root "$RAW/slr28/RIRS_NOISES/simulated_rirs" --pattern "**/*.wav" \
    --group-by-parent --splits train:0.9,val:0.05,test:0.05 --out "$MAN"
python scripts/prepare_manifests.py files --name rir --root "$RAW/slr28/RIRS_NOISES/real_rirs_isotropic_noises" --pattern "*.wav" \
    --exclude noise --splits train:0.9,val:0.05,test:0.05 --out "$MAN" --append

python scripts/make_testset.py --data configs/data/production.yaml --out data/testset --n 200
# dev set for checkpoint selection: same conditions, val split (dev-clean speakers, DNS5 val noise)
python scripts/make_testset.py --data configs/data/production.yaml --out data/devset --n 40 --split val --seed 7
