"""Write the fixed A/B/C test set, or a dev set for checkpoint selection.

    python scripts/make_testset.py --data configs/data/synthetic.yaml --out data/testset_synth --n 10
    python scripts/make_testset.py --data configs/data/production.yaml --out data/testset --n 200
    # dev set: same conditions, built from the val split (speakers/noise not in test)
    python scripts/make_testset.py --data configs/data/production.yaml --out data/devset --n 40 --split val --seed 7
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nbvoice.config import load_yaml  # noqa: E402
from nbvoice.testset import write_testset  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=200, help="items per condition")
ap.add_argument("--seconds", type=float, default=4.0)
ap.add_argument("--seed", type=int, default=2024)
ap.add_argument("--split", default="test", choices=["train", "val", "test"], help="data split to draw from")
a = ap.parse_args()
names = write_testset(load_yaml(a.data), a.out, a.n, a.seconds, a.seed, split=a.split)
print(f"wrote {len(names)} conditions x {a.n} items ({a.split} split) to {a.out}")
