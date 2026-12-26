"""Compare settings trained with several seeds, from result files of nbvoice.evaluate.

Each system is NAME=a.json[,b.json...], one file per seed (each file holds one
enhancer). Per item, the metric is averaged over the seeds, then the systems
are compared on the same items. The interval covers the choice of test items,
NOT the choice of seeds: also compare single seeds of one setting to see how
much the seed alone moves the numbers.

    python scripts/compare_seeds.py --system base=b0.json,b1.json --system new=n0.json,n1.json \
        --diff new,base --out results/x.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nbvoice.evaluate import ci_markdown, diff_markdown, summarize, to_markdown  # noqa: E402


def load_items(path):
    d = json.load(open(path))
    if len(d) != 1:
        raise SystemExit(f"{path}: expected one enhancer, found {len(d)}")
    return next(iter(d.values()))["items"]


def seed_mean(items: list[dict]) -> dict:
    for it in items[1:]:
        if {c: {k: len(v) for k, v in m.items()} for c, m in it.items()} != {c: {k: len(v) for k, v in m.items()} for c, m in items[0].items()}:
            raise SystemExit("the result files were computed on different test sets")
    return {c: {k: list(np.mean([it[c][k] for it in items], axis=0)) for k in items[0][c]} for c in items[0]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", action="append", required=True, metavar="NAME=FILE[,FILE...]")
    ap.add_argument("--diff", action="append", default=[], metavar="A,B", help="paired difference A - B")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = {}
    for spec in a.system:
        name, _, files = spec.partition("=")
        res[name] = summarize(seed_mean([load_items(f) for f in files.split(",")]))
    parts = [to_markdown(res), ci_markdown(res)]
    for spec in a.diff:
        x, y = spec.split(",")
        parts.append(diff_markdown(res[x], res[y], x, y))
    md = "\n\n".join(parts) + "\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
