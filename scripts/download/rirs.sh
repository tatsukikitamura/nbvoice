#!/usr/bin/env bash
# Room impulse responses — Apache-2.0
#   OpenSLR 28 "RIRS_NOISES" (real + simulated RIRs, point-source noises), 1.3 GB  https://www.openslr.org/28
# (OpenSLR 26 is not downloaded: its simulated RIRs are byte-identical to
#  RIRS_NOISES/simulated_rirs in OpenSLR 28.)
source "$(dirname "$0")/_common.sh"
DEST=${1:-data/raw}
[ -d "$DEST/slr28/RIRS_NOISES" ] || fetch_zip https://www.openslr.org/resources/28/rirs_noises.zip "$DEST/slr28"
