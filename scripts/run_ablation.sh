#!/usr/bin/env bash
# Train the loss settings compared in docs/results.md, two seeds each, three runs side by side
# (one thread per run). Needs scripts/prepare_ablation.sh first. About 95 minutes on 4 cores.
# Compare afterwards with scripts/compare_seeds.py.
set -euo pipefail
OUT=${OUT:-runs/abl}
export OMP_NUM_THREADS=1
mkdir -p "$OUT"
for s in ${SEEDS:-0 1}; do
    run() {
        local name=$1; shift
        python -m nbvoice.train --config configs/train/ablation.yaml --out "$OUT/${name}_s$s" \
            --set train.seed="$s" "$@" > "$OUT/${name}_s$s.log" 2>&1
    }
    pids=()
    run base & pids+=($!)
    run sisdr03 --set train.loss.w_sisdr=0.3 & pids+=($!)
    run specnorm --set train.loss.spec_level_dbfs=-24 & pids+=($!)
    for p in "${pids[@]}"; do wait "$p"; done
done
