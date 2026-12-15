#!/usr/bin/env bash
# MUSAN (OpenSLR 17) — page states CC BY 4.0; individual files carry their own
# licences (see musan/*/LICENSE). Used here as the held-out TEST noise. 11 GB.
source "$(dirname "$0")/_common.sh"
DEST=${1:-data/raw/musan}
[ -d "$DEST/musan" ] || fetch_targz https://www.openslr.org/resources/17/musan.tar.gz "$DEST"
