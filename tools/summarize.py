"""Recompute method-level means from the released, anonymized benchmark measurements."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean

QUALITY = ("bit_accuracy", "psnr_db")


def summarize(path):
    groups = defaultdict(list)
    keys = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = row["method"], row["pair_id"]
            if key in keys:
                raise ValueError(f"Duplicate measurement {key}")
            keys.add(key)
            groups[key[0]].append(row)
    if not groups:
        raise ValueError("Empty benchmark.")
    rows = []
    for name, items in groups.items():
        rows.append(dict(method=name, **{k: fmean(float(x[k]) for x in items) for k in QUALITY}))
    means = {k: fmean(r[k] for r in rows) for k in QUALITY}
    return [*rows, dict(method="Mean", **means)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("results/per_image.csv"))
    p.add_argument("--csv", type=Path, help="Optional new CSV")
    args = p.parse_args()
    rows = summarize(args.input)
    print(f"{'Method':<22}{'Bit accuracy':>15}{'PSNR (dB)':>14}")
    for r in rows:
        print(f"{r['method']:<22}{r['bit_accuracy']:>15.2%}{r['psnr_db']:>14.2f}")
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
