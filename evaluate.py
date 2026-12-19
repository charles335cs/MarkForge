"""Evaluate target PSNR and, with a ground truth and a reader, payload bit accuracy."""

import argparse
import csv
from pathlib import Path
from statistics import fmean

from watermark_forgery import BITS, METHODS
from watermark_forgery.images import (
    bit_accuracy,
    psnr,
    read_pairs,
    read_rgb,
    rgb_hash,
    write_table,
)

LIVE = {"DWTDCT": "dwtDct", "RivaGan": "rivaGan"}


def live_reader(method):
    try:
        from imwatermark import WatermarkDecoder
    except ImportError as e:
        raise RuntimeError("Install requirements-eval.txt for the optional live readers.") from e
    if method == "RivaGan":
        WatermarkDecoder.loadModel()
    decoder = WatermarkDecoder("bits", BITS[METHODS.index(method)])

    def decode(rgb):
        bgr = rgb[:, :, ::-1].copy()
        bits = decoder.decode(bgr, LIVE[method])
        return "".join(str(int(x)) for x in bits)

    return decode


def load_records(path):
    out = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"image", "rgb_sha256", "decoded_bits", "method"}.issubset(reader.fieldnames or []):
            raise ValueError("Reader CSV needs image,method,rgb_sha256,decoded_bits.")
        for row in reader:
            if row["image"] in out:
                raise ValueError(f"Duplicate reader row for {row['image']}.")
            out[row["image"]] = row
    return out


def verified_bits(records, name, method, image):
    record = records.get(name)
    if record is None or record["method"] != method or record["rgb_sha256"] != rgb_hash(image):
        raise ValueError(
            f"No matching decoder record for {name}. Decode this output again or omit --decoded."
        )
    return record["decoded_bits"]


def evaluate(args):
    items = read_pairs(args.manifest, evaluation=True)
    method = args.live or args.method
    if method:
        items = [p for p in items if p.method == method]
    if not items:
        raise ValueError(f"No items for {method}.")
    records = load_records(args.decoded) if args.decoded else None
    reader = live_reader(args.live) if args.live else None
    rows = []
    for pair in items:
        rgb = read_rgb(args.images / pair.name)
        target = read_rgb(pair.target, resize=not args.native)
        row = {"image": pair.name, "psnr_db": psnr(rgb, target)}
        if reader or records is not None:
            if pair.method not in METHODS or len(pair.bits) != BITS[METHODS.index(pair.method)]:
                raise ValueError(f"{pair.name} needs a method and the actual embedded payload.")
            value = reader(rgb) if reader else verified_bits(records, pair.name, pair.method, rgb)
            row["bit_accuracy"] = bit_accuracy(pair.bits, value)
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("examples/test.csv"))
    p.add_argument("--images", type=Path, required=True, help="Folder of output PNGs")
    p.add_argument("--native", action="store_true", help="Compare against native-size targets")
    p.add_argument("--method", choices=METHODS, help="Filter the manifest")
    p.add_argument("--csv", type=Path, help="Write per-image measurements to a new CSV")
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--decoded", type=Path, help="Decoder CSV bound to the exact RGB pixels by SHA-256"
    )
    g.add_argument(
        "--live", choices=LIVE, help="Run the selected optional decoder on matching images"
    )
    args = p.parse_args()
    if args.method and args.live and args.method != args.live:
        p.error("Conflicting method filters.")
    try:
        rows = evaluate(args)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        p.error(str(exc))
    if args.csv:
        write_table(args.csv, rows)
    fields = ["bit_accuracy", "psnr_db"] if "bit_accuracy" in rows[0] else ["psnr_db"]
    print(
        "Bit accuracy source:",
        "live decoder"
        if args.live
        else "saved decoder outputs"
        if args.decoded
        else "unavailable (quality only)",
    )
    print(f"{'image':<26}" + "".join(f"{k:>17}" for k in fields))
    for r in rows:
        print(f"{r['image']:<26}" + "".join(f"{r[k]:>17.6f}" for k in fields))
    print(f"{'Image mean':<26}" + "".join(f"{fmean(r[k] for r in rows):>17.6f}" for k in fields))


if __name__ == "__main__":
    main()
