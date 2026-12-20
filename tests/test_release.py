"""Offline checks. The model smoke test runs when the release asset is installed."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from evaluate import load_records, verified_bits
from tools.summarize import summarize
from watermark_forgery import BITS, METHODS, SingleTransfer
from watermark_forgery.images import (
    as_batch,
    bit_accuracy,
    psnr,
    read_pairs,
    read_rgb,
    render_native,
)

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"


class TestRelease(unittest.TestCase):
    def test_measurements(self):
        self.assertEqual(bit_accuracy("0100", "0101"), 0.75)
        for text in ["", "0", "a111"]:
            with self.assertRaises(ValueError):
                bit_accuracy("0100", text)
        x = np.zeros((2, 2, 3), dtype=np.uint8)
        self.assertAlmostEqual(psnr(x, x + 1), 48.1308036, places=6)
        self.assertTrue(np.array_equal(render_native(x, torch.ones(3, 256, 256)), x + 1))

    def test_pairs(self):
        pairs = read_pairs(EX / "test.csv")
        self.assertTrue(all(not p.method and not p.bits for p in pairs))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pairs.csv"
            path.write_text("source,target\na/a.jpg,b.png\nb/A.png,c.png\n")
            with self.assertRaises(ValueError):
                read_pairs(path)

    def test_images(self):
        rows = read_pairs(EX / "test.csv", evaluation=True)
        self.assertEqual(tuple(p.method for p in rows), METHODS)
        records = load_records(EX / "decoded.csv")
        for pair, k in zip(rows, BITS, strict=True):
            self.assertEqual(len(pair.bits), k)
            self.assertEqual(read_rgb(pair.source).shape, (256, 256, 3))
            rgb = read_rgb(EX / "reference" / pair.name)
            self.assertTrue(np.isfinite(psnr(rgb, read_rgb(pair.target))))
            bits = verified_bits(records, pair.name, pair.method, rgb)
            self.assertTrue(0 <= bit_accuracy(pair.bits, bits) <= 1)
            rgb[0, 0, 0] ^= 1
            with self.assertRaises(ValueError):
                verified_bits(records, pair.name, pair.method, rgb)

    def test_benchmark(self):
        rows = summarize(ROOT / "results/per_image.csv")
        self.assertEqual(len(rows), 11)
        with (ROOT / "results/per_image.csv").open() as f:
            cases = list(csv.DictReader(f))
            self.assertEqual(len(cases), 1000)
            self.assertEqual(len({r["pair_id"] for r in cases}), 100)
        with (ROOT / "results/benchmark.csv").open() as f:
            for x, y in zip(rows, csv.DictReader(f), strict=True):
                self.assertEqual(x["method"], y["method"])
                for key in ("bit_accuracy", "psnr_db"):
                    self.assertAlmostEqual(x[key], float(y[key]))
        self.assertAlmostEqual(rows[-1]["bit_accuracy"], 0.95167644345)
        self.assertAlmostEqual(rows[-1]["psnr_db"], 42.86821386)
        self.assertEqual(sum(x["bit_accuracy"] > 0.9 for x in rows[:-1]), 8)

    @unittest.skipUnless((ROOT / "weights/shared_distilled.pt").is_file(), "Install model separately")
    def test_cpu(self):
        torch.set_num_threads(3)
        model = SingleTransfer(ROOT / "weights/shared_distilled.pt", "cpu")
        pair = read_pairs(EX / "test.csv")[6]
        out = model(as_batch([read_rgb(pair.source)]), as_batch([read_rgb(pair.target)]))
        self.assertEqual(out._fields, ("image", "source_residual", "target_delta"))
        actual = out.image[0].permute(1, 2, 0).numpy()
        expected = read_rgb(EX / "reference" / pair.name)
        self.assertLess(np.abs(actual.astype(float) - expected).mean(), 0.5)

    @unittest.skipUnless((ROOT / "weights/shared_distilled.pt").is_file(), "Install model separately")
    def test_mixed_batch_uses_one_adapter(self):
        torch.set_num_threads(3)
        model = SingleTransfer(ROOT / "weights/shared_distilled.pt", "cpu")
        pairs = read_pairs(EX / "test.csv")[:2]
        seen = []
        hook = model.adapter.register_forward_hook(lambda m, ins, out: seen.append(len(out)))
        try:
            result = model(
                as_batch([read_rgb(p.source) for p in pairs]),
                as_batch([read_rgb(p.target) for p in pairs]),
            )
        finally:
            hook.remove()
        self.assertEqual(seen, [2])
        self.assertEqual(tuple(result.image.shape), (2, 3, 256, 256))
