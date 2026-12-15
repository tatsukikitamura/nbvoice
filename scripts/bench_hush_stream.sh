#!/usr/bin/env bash
# Streaming (10 ms frame) speed of Hush, built from its own source, for comparison with
#   rust/target/release/nbvoice-enhance --bench SECONDS
# Builds external/hush/repo/native/weya_nc_build (Hush's C-ABI library: DeepFilterNet df v0.5.3
# + tract 0.19; MIT / Apache-2.0) and times weya_nc_process_frame with scripts/hush_stream/bench.c,
# using the same pseudo-noise input, warm-up and timing as the Rust benchmark.
# Needs: bash scripts/setup_hush.sh external/hush, cargo, a C compiler.
# Usage: bash scripts/bench_hush_stream.sh [input_sr=8000] [seconds=10]
set -euo pipefail
HUSH=${HUSH_DIR:-external/hush}
SR=${1:-8000}
SEC=${2:-10}
TARGET=${CARGO_TARGET_DIR:-$PWD/runs/hush_stream_target}
(cd "$HUSH/repo/native/weya_nc_build/weya_nc" && CARGO_TARGET_DIR="$TARGET" cargo build --release)
cc -O2 -Wall -I "$HUSH/repo/deployment/include" scripts/hush_stream/bench.c \
   -L "$TARGET/release" -lweya_nc -Wl,-rpath,"$TARGET/release" -o "$TARGET/hush_bench"
"$TARGET/hush_bench" "$HUSH/repo/deployment/models/advanced_dfnet16k_model_best_onnx.tar.gz" "$SR" "$SEC"
