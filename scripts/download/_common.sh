# Shared helpers. Each archive is unpacked into its own directory under $DEST.
set -euo pipefail
fetch_targz() { # url dest_dir
  mkdir -p "$2"
  echo "downloading $1 -> $2"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$2/.part.tar.gz" "$1"
  tar -xzf "$2/.part.tar.gz" -C "$2" && rm "$2/.part.tar.gz"
}
fetch_zip() { # url dest_dir
  mkdir -p "$2"
  echo "downloading $1 -> $2"
  curl -fL --retry 5 --retry-delay 5 -C - -o "$2/.part.zip" "$1"
  python3 -I -m zipfile -e "$2/.part.zip" "$2" && rm "$2/.part.zip"
}
