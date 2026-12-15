#!/usr/bin/env bash
# Fetch the official ONNX Runtime C library (MIT License) for the Rust `ort` backend.
#   https://github.com/microsoft/onnxruntime/releases
# Then:  export ORT_DYLIB_PATH=$PWD/external/onnxruntime/lib/libonnxruntime.so
set -euo pipefail
VER=${ORT_VERSION:-1.31.1}
DEST=${1:-external/onnxruntime}
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) PKG=onnxruntime-linux-x64-$VER ;;
  Linux-aarch64) PKG=onnxruntime-linux-aarch64-$VER ;;
  Darwin-arm64) PKG=onnxruntime-osx-arm64-$VER ;;
  *) echo "unsupported platform; download manually from the releases page" >&2; exit 1 ;;
esac
mkdir -p "$DEST"
curl -fL --retry 3 "https://github.com/microsoft/onnxruntime/releases/download/v$VER/$PKG.tgz" | tar -xz -C "$DEST" --strip-components=1
ls "$DEST/lib"
echo "export ORT_DYLIB_PATH=$(cd "$DEST" && pwd)/lib/$(ls "$DEST/lib" | grep -E '^libonnxruntime\.(so|dylib)$' | head -1)"
