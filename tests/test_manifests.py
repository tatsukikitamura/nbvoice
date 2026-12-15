import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_manifests.py"


def _run(*args):
    subprocess.run([sys.executable, str(SCRIPT), *args], check=True, capture_output=True)


def _read(p):
    return [json.loads(l) for l in open(p)] if p.exists() else []


def _fake_corpus(root: Path, n_spk=40):
    for s in range(n_spk):
        d = root / "sub" / str(100 + s) / "1"
        d.mkdir(parents=True)
        for u in range(2):
            sf.write(d / f"{s}-{u}.flac", np.zeros(16000 * 2, np.float32), 16000)


def test_speech_splits_are_speaker_disjoint_and_deterministic(tmp_path):
    _fake_corpus(tmp_path / "c")
    out = tmp_path / "m"
    args = ["speech", "--root", str(tmp_path / "c"), "--subsets", "sub", "--splits", "train:0.7,val:0.3", "--out", str(out)]
    _run(*args)
    first = {p.name: p.read_text() for p in out.glob("*.jsonl")}
    spk = {}
    for p in out.glob("speech_*.jsonl"):
        rows = _read(p)
        assert all(r["sr"] == 16000 and r["duration"] == 2.0 for r in rows)
        spk[p.stem] = {r["speaker"] for r in rows}
    names = list(spk)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (spk[names[i]] & spk[names[j]]), (names[i], names[j])
    assert sum(len(v) for v in spk.values()) == 40
    assert spk["speech_interferer_train"] and spk["speech_primary_train"]
    _run(*args)  # re-run gives identical files
    assert first == {p.name: p.read_text() for p in out.glob("*.jsonl")}


def test_files_manifest_with_exclude_and_min_seconds(tmp_path):
    root = tmp_path / "n"
    root.mkdir()
    for i in range(30):
        sf.write(root / f"noise_{i}.wav", np.zeros(8000 if i % 10 else 100, np.float32), 16000)
    sf.write(root / "skip_me.wav", np.zeros(8000, np.float32), 16000)
    out = tmp_path / "m"
    _run("files", "--name", "noise", "--root", str(root), "--exclude", "skip_me", "--min-seconds", "0.1",
         "--splits", "train:0.8,test:0.2", "--out", str(out))
    rows = _read(out / "noise_train.jsonl") + _read(out / "noise_test.jsonl")
    assert len(rows) == 27  # 3 short files and the excluded one dropped
    assert not {r["path"] for r in _read(out / "noise_train.jsonl")} & {r["path"] for r in _read(out / "noise_test.jsonl")}
