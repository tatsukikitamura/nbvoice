#!/usr/bin/env bash
# Fetch Hush (Apache-2.0) for the comparison in scripts/compare_hush.py.
#   code       : https://github.com/pulp-vision/Hush
#   checkpoint : https://huggingface.co/weya-ai/hush  (model_best.ckpt, ~9.2 MB)
# Also needs:  pip install DeepFilterLib   (libdf; MIT/Apache-2.0; builds from source with Rust on Python 3.13)
# Nothing from Hush is committed to this repository.
set -euo pipefail
DEST=${1:-external/hush}
HF_REV=${HUSH_HF_REVISION:-a55d932cbf6344d284ac985f21e7f6e5bc4d38a5}
mkdir -p "$DEST"
if [ ! -d "$DEST/repo/.git" ]; then
  git clone --depth 1 https://github.com/pulp-vision/Hush.git "$DEST/repo"
fi
git -C "$DEST/repo" rev-parse HEAD > "$DEST/repo_commit.txt"
if [ ! -f "$DEST/model_best.ckpt" ]; then
  curl -fL --retry 3 -o "$DEST/model_best.ckpt" "https://huggingface.co/weya-ai/hush/resolve/${HF_REV}/model_best.ckpt"
fi
curl -fsL -o "$DEST/LICENSE.hush" "https://huggingface.co/weya-ai/hush/resolve/${HF_REV}/LICENSE"
echo "$HF_REV" > "$DEST/hf_revision.txt"
python3 -c "import libdf" 2>/dev/null || echo "WARNING: DeepFilterLib (libdf) is not installed: pip install DeepFilterLib"
sha256sum "$DEST/model_best.ckpt"
