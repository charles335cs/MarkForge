"""Predict an image from a marked source and a clean target, with no decoder."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from watermark_forgery import METHODS, SingleTransfer
from watermark_forgery.images import (
    Pair,
    as_batch,
    psnr,
    read_pairs,
    read_rgb,
    render_native,
    rgb_hash,
)
from watermark_forgery.model import DEFAULT_WEIGHTS, resolve_device


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--source", type=Path, help="Single watermarked RGB source")
    g.add_argument("--manifest", type=Path, help="CSV with source,target paths relative to the CSV")
    p.add_argument("--target", type=Path, help="Clean target for --source")
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument(
        "--output", type=Path, required=True, help="New directory for PNGs and predictions.json"
    )
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    p.add_argument("--batch-size", type=int, help="Defaults to 10 on CUDA or 2 on CPU")
    p.add_argument(
        "--native", action="store_true", help="Resample only the delta for native-size output"
    )
    p.add_argument("--save-residuals", action="store_true", help="Export signed HWC NumPy arrays")
    a = p.parse_args()
    if bool(a.source) != bool(a.target):
        p.error("Use --source with --target, or --manifest alone.")
    if a.batch_size is not None and a.batch_size < 1:
        p.error("--batch-size must be positive.")
    if a.output.exists():
        p.error(f"Choose a new output folder. {a.output} already exists.")
    return a


def main():
    args = arguments()
    pairs = read_pairs(args.manifest) if args.manifest else [Pair(args.source, args.target)]
    for pair in pairs:
        for path in [pair.source, pair.target]:
            if not path.is_file():
                raise FileNotFoundError(path)
    device = resolve_device(args.device)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    batch = args.batch_size or (10 if device.type == "cuda" else 2)
    model = SingleTransfer(args.weights, device)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    if args.save_residuals:
        (dest / "residuals").mkdir()
    rows = []
    print(f"{len(pairs)} pairs on {device}")
    for offset in range(0, len(pairs), batch):
        chunk = pairs[offset : offset + batch]
        src = as_batch([read_rgb(p.source, resize=True) for p in chunk])
        targets = [read_rgb(p.target, resize=True) for p in chunk]
        out = model(src, as_batch(targets))
        for i, pair in enumerate(chunk):
            x = targets[i]
            if args.native:
                x = read_rgb(pair.target)
                png = render_native(x, out.target_delta[i])
            else:
                png = out.image[i].permute(1, 2, 0).cpu().numpy()
            Image.fromarray(png).save(dest / pair.name)
            if args.save_residuals:
                stem = dest / "residuals" / pair.source.stem
                np.save(
                    f"{stem}_source.npy",
                    out.source_residual[i].permute(1, 2, 0).cpu().numpy(),
                    allow_pickle=False,
                )
                np.save(f"{stem}_target.npy", png.astype(np.int16) - x, allow_pickle=False)
            quality = psnr(x, png)
            route = METHODS[int(out.route[i])]
            rows.append(
                {
                    "image": pair.name,
                    "route": route,
                    "width": png.shape[1],
                    "height": png.shape[0],
                    "psnr_db": round(quality, 6) if np.isfinite(quality) else "inf",
                    "rgb_sha256": rgb_hash(png),
                }
            )
            print(f"{pair.name:<26} {route:<18} {quality:6.2f} dB")
    (dest / "predictions.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} images to {dest}")


if __name__ == "__main__":
    main()
