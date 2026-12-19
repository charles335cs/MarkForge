"""Image, manifest and measurement conventions shared by both entry points."""

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

from .source import make_rgb


@dataclass(frozen=True)
class Pair:
    source: Path
    target: Path
    method: str = ""
    bits: str = ""

    @property
    def name(self):
        return self.source.stem + ".png"


def read_pairs(path, *, evaluation=False):
    """Only evaluation reads optional method and ground-truth columns."""
    path = Path(path)
    pairs = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"source", "target"}.issubset(reader.fieldnames or ()):
            raise ValueError("A manifest needs source and target columns.")
        seen = set()
        for i, row in enumerate(reader, start=2):
            if not all(row.get(k) for k in ("source", "target")):
                raise ValueError(f"Missing image path at row {i}.")
            pair = Pair(
                path.parent / row["source"],
                path.parent / row["target"],
                (row.get("method") or "") if evaluation else "",
                (row.get("bits") or "") if evaluation else "",
            )
            if pair.name.casefold() in seen:
                raise ValueError(f"Duplicate output {pair.name}. Use unique source stems.")
            seen.add(pair.name.casefold())
            pairs.append(pair)
    if not pairs:
        raise ValueError("Empty manifest.")
    return pairs


def write_table(path, rows):
    with Path(path).open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_rgb(path, *, resize=False):
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        if resize and rgb.size != (256, 256):
            rgb = rgb.resize((256, 256), Image.Resampling.BILINEAR)
        return np.array(rgb)


def as_batch(images):
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous()


def render_native(target, delta):
    """Resize only the predicted delta, then clip and round once on the full-size target."""
    d = F.interpolate(
        delta[None].cpu().float(), size=target.shape[:2], mode="bilinear", align_corners=False
    )
    dst = as_batch([target])
    return make_rgb(dst, d).byte()[0].permute(1, 2, 0).numpy()


def rgb_hash(image):
    """SHA-256 of the contiguous row-major HWC RGB bytes, independent of PNG metadata."""
    return hashlib.sha256(image.tobytes(order="C")).hexdigest()


def psnr(a, b):
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch {a.shape} versus {b.shape}. Check --native.")
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255**2 / mse))


def bit_accuracy(bits, decoded):
    if not bits or len(bits) != len(decoded) or set(bits + decoded) - {"0", "1"}:
        raise ValueError("Expected equal-length nonempty binary strings.")
    return sum(i == j for i, j in zip(bits, decoded, strict=True)) / len(bits)
