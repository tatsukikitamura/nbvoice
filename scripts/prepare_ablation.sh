#!/usr/bin/env bash
# Data for configs/data/ablation.yaml: a CPU-sized version of prepare_production.sh with the same
# split rules (speakers disjoint across splits and roles; test noise from a different corpus).
# Run from the repository root. RAW can be shared with prepare_production.sh.
set -euo pipefail
RAW=${RAW:-data/raw}
MAN=${MAN:-data/manifests_ablation}
N_DEV=${N_DEV:-20}
N_TEST=${N_TEST:-60}

scripts/download/librispeech.sh "$RAW/librispeech" dev-clean test-clean train-clean-100
scripts/download/rirs.sh "$RAW"
scripts/download/dns5_noise.sh "$RAW/dns5_noise" freesound_000 audioset_000

rm -f "$MAN"/*.jsonl
LS="$RAW/librispeech/LibriSpeech"
python scripts/prepare_manifests.py speech --root "$LS" --subsets train-clean-100 --splits train:1 --out "$MAN"
python scripts/prepare_manifests.py speech --root "$LS" --subsets dev-clean  --splits val:1  --out "$MAN" --append
python scripts/prepare_manifests.py speech --root "$LS" --subsets test-clean --splits test:1 --out "$MAN" --append
python scripts/prepare_manifests.py files --name noise --root "$RAW/dns5_noise" --pattern "**/*.wav" \
    --min-seconds 1 --splits train:0.98,val:0.02 --out "$MAN"
python scripts/prepare_manifests.py files --name noise --root "$RAW/slr28/RIRS_NOISES/pointsource_noises" --pattern "*.wav" \
    --min-seconds 1 --splits test:1 --out "$MAN" --append
python scripts/prepare_manifests.py files --name rir --root "$RAW/slr28/RIRS_NOISES/simulated_rirs" --pattern "**/*.wav" \
    --group-by-parent --splits train:0.9,val:0.05,test:0.05 --out "$MAN"
python scripts/prepare_manifests.py files --name rir --root "$RAW/slr28/RIRS_NOISES/real_rirs_isotropic_noises" --pattern "*.wav" \
    --exclude noise --splits train:0.9,val:0.05,test:0.05 --out "$MAN" --append

python scripts/make_testset.py --data configs/data/ablation.yaml --out data/devset_ablation --n "$N_DEV" --split val --seed 7
python scripts/make_testset.py --data configs/data/ablation.yaml --out data/testset_ablation --n "$N_TEST"
