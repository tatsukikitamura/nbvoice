"""Build JSONL manifests (path, speaker, duration, sr) with deterministic,
speaker-disjoint splits.

Speakers (speech) and files (noise / RIR) are assigned to splits by a hash of
their ID, so the assignment never changes when files are added or the script
is re-run. Within each split, speakers are further divided into a "primary"
pool and an "interferer" pool that never share a speaker.

Examples
--------
# production: LibriSpeech train sets -> train, dev-clean -> val, test-clean -> test
python scripts/prepare_manifests.py speech --root data/raw/librispeech/LibriSpeech \
    --subsets train-clean-100 train-clean-360 --splits train:1 --out data/manifests
python scripts/prepare_manifests.py speech --root data/raw/librispeech/LibriSpeech --subsets dev-clean --splits val:1 --out data/manifests
python scripts/prepare_manifests.py speech --root data/raw/librispeech/LibriSpeech --subsets test-clean --splits test:1 --out data/manifests

# noise: DNS5 for train/val, MUSAN noise as the held-out test noise
python scripts/prepare_manifests.py files --name noise --root data/raw/dns5_noise --pattern "**/*.wav" --splits train:0.98,val:0.02 --out data/manifests
python scripts/prepare_manifests.py files --name noise --root data/raw/musan/musan/noise --pattern "**/*.wav" --splits test:1 --out data/manifests --append
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import soundfile as sf


def _unit(key: str, salt: str) -> float:
    h = hashlib.sha1(f"{salt}:{key}".encode()).hexdigest()
    return int(h[:12], 16) / float(16**12)


def parse_splits(s: str) -> list[tuple[str, float]]:
    out = []
    for part in s.split(","):
        name, frac = part.split(":")
        out.append((name, float(frac)))
    total = sum(f for _, f in out)
    acc, res = 0.0, []
    for name, f in out:
        acc += f / total
        res.append((name, acc))
    return res


def assign(key: str, splits, salt: str) -> str:
    u = _unit(key, salt)
    for name, edge in splits:
        if u < edge:
            return name
    return splits[-1][0]


def info(path: Path) -> dict | None:
    try:
        i = sf.info(str(path))
    except Exception:
        return None
    return {"path": str(path.resolve()), "duration": round(i.frames / i.samplerate, 3), "sr": i.samplerate}


def write(out_dir: Path, name: str, rows_by_split: dict, append: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in rows_by_split.items():
        p = out_dir / f"{name}_{split}.jsonl"
        with open(p, "a" if append else "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        hours = sum(r["duration"] for r in rows) / 3600
        spk = len({r.get("speaker") for r in rows}) if rows and "speaker" in rows[0] else None
        print(f"{p}: {len(rows)} files, {hours:.2f} h" + (f", {spk} speakers" if spk else ""))


def cmd_speech(a):
    root = Path(a.root)
    splits = parse_splits(a.splits)
    spk_dirs = {}
    for subset in a.subsets:
        for spk_dir in sorted((root / subset).iterdir()):
            if spk_dir.is_dir():
                spk_dirs.setdefault(f"{a.corpus}-{spk_dir.name}", []).append(spk_dir)
    by_split = {}
    for spk in spk_dirs:
        by_split.setdefault(assign(spk, splits, "split"), []).append(spk)
    role = {}
    for split, spks in by_split.items():
        for spk in spks:
            role[spk] = "interferer" if _unit(spk, "role") < a.interferer_frac else "primary"
        # small splits: make sure both pools are non-empty (lowest / highest role hash moves)
        ranked = sorted(spks, key=lambda k: _unit(k, "role"))
        if len(spks) >= 2 and a.interferer_frac > 0:
            if not any(role[k] == "interferer" for k in spks):
                role[ranked[0]] = "interferer"
            if not any(role[k] == "primary" for k in spks):
                role[ranked[-1]] = "primary"
    rows = {}
    for spk, dirs in spk_dirs.items():
        split = assign(spk, splits, "split")
        for d in dirs:
            for f in sorted(d.rglob("*")):
                if f.suffix.lower() not in (".flac", ".wav"):
                    continue
                r = info(f)
                if r and r["duration"] >= a.min_seconds:
                    rows.setdefault((role[spk], split), []).append({**r, "speaker": spk})
    for rl in ("primary", "interferer"):
        write(Path(a.out), f"speech_{rl}", {s: rows.get((rl, s), []) for s, _ in splits}, a.append)


def cmd_files(a):
    root = Path(a.root)
    splits = parse_splits(a.splits)
    rows = {s: [] for s, _ in splits}
    files = sorted({p for pat in a.pattern for p in root.glob(pat) if p.is_file()})
    for f in files:
        rel = str(f.relative_to(root))
        if any(x in rel for x in a.exclude):
            continue
        r = info(f)
        if r is None or r["duration"] < a.min_seconds:
            continue
        key = str(f.parent.relative_to(root)) if a.group_by_parent else rel
        rows[assign(key, splits, a.name)].append(r)
    write(Path(a.out), a.name, rows, a.append)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("speech", help="corpus laid out as <root>/<subset>/<speaker>/... (LibriSpeech, LibriTTS)")
    s.add_argument("--root", required=True)
    s.add_argument("--subsets", nargs="+", required=True)
    s.add_argument("--corpus", default="libri", help="speaker-ID prefix; LibriSpeech and LibriTTS share IDs, so use the same prefix")
    s.add_argument("--splits", default="train:1")
    s.add_argument("--interferer-frac", type=float, default=0.3, help="share of speakers used only as competing talkers")
    s.add_argument("--min-seconds", type=float, default=1.0)
    s.add_argument("--out", default="data/manifests")
    s.add_argument("--append", action="store_true")
    s.set_defaults(fn=cmd_speech)
    f = sub.add_parser("files", help="noise or RIR files")
    f.add_argument("--name", required=True, help="manifest prefix, e.g. noise or rir")
    f.add_argument("--root", required=True)
    f.add_argument("--pattern", nargs="+", default=["**/*.wav"])
    f.add_argument("--exclude", nargs="*", default=[])
    f.add_argument("--splits", default="train:0.9,val:0.05,test:0.05")
    f.add_argument("--min-seconds", type=float, default=0.0)
    f.add_argument("--group-by-parent", action="store_true", help="split by directory (e.g. one simulated room) instead of by file")
    f.add_argument("--out", default="data/manifests")
    f.add_argument("--append", action="store_true")
    f.set_defaults(fn=cmd_files)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
