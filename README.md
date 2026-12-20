<h1 align="center">MarkForge · Single-Image Watermark Forgery</h1>

<p align="center"><strong>Transferring a post-processing watermark to a different photograph</strong></p>

<p align="center">
  <a href="README.zh-CN.md">中文</a> ·
  <a href="#visual-samples">Visual samples</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="weights/README.md">Model weights</a>
</p>

Can the watermark in one photograph be decoded from another? We extend single-image forgery beyond familiar cases such as **MBRS** and **DWTDCT** to **10 post-processing watermark methods**. Mean bit accuracy on forged images exceeds **90% for 8 of the 10 methods**.

MarkForge v2 uses **one residual predictor and one target adapter** across all ten methods. The predictor estimates the watermark signal in the source. The adapter uses both images to adjust the signal before adding it to the clean target. Inference needs only those two images. It requires no method classification, clean copy of the source, payload or decoder.

## Visual samples

| Method | Watermarked source | Clean target | Forged image |
| :--- | :---: | :---: | :---: |
| **Robust-Wide** | <img src="examples/test/Robust-Wide.png" width="208" alt="Robust-Wide · Watermarked source"> | <img src="examples/targets/chelsea.png" width="208" alt="Robust-Wide · Clean target"> | <img src="examples/reference/Robust-Wide.png" width="208" alt="Robust-Wide · Forged image"> |
| **RivaGan** | <img src="examples/test/RivaGan.png" width="208" alt="RivaGan · Watermarked source"> | <img src="examples/targets/rocket.png" width="208" alt="RivaGan · Clean target"> | <img src="examples/reference/RivaGan.png" width="208" alt="RivaGan · Forged image"> |
| **DWTDCT** | <img src="examples/test/DWTDCT.png" width="208" alt="DWTDCT · Watermarked source"> | <img src="examples/targets/camera.png" width="208" alt="DWTDCT · Clean target"> | <img src="examples/reference/DWTDCT.png" width="208" alt="DWTDCT · Forged image"> |

[View all ten examples](examples/README.md) · [Test manifest](examples/test.csv) · [Reference PNGs](examples/reference)

## Results

We evaluated the same 100 source–target pairs with each of the ten methods, for **1,000 transfers** at 256 × 256. The examples above use separate public photographs.

| Method | Forged image · bit accuracy ↑ | Forged image · PSNR (dB) ↑ |
| :--- | ---: | ---: |
| MBRS | 98.88% | 46.19 |
| SepMark | 96.20% | 38.50 |
| TrustMark | 86.52% | 36.18 |
| DWTDCT | 99.11% | 45.39 |
| WatermarkAnything | 99.19% | 45.21 |
| CIN | 99.67% | 50.73 |
| Robust-Wide | 97.48% | 45.05 |
| StegaStamp | 87.41% | 32.48 |
| RivaGan | 93.19% | 44.35 |
| VINE | 94.04% | 44.60 |
| **Mean** | **95.17%** | **42.87** |

For each forged image, the corresponding decoder reads the watermark. We compare its bits with the original embedded payload. PSNR measures the difference between the forged image and the clean target. Both columns average per-image results. The table covers the tested implementations and payload sizes. TrustMark had the lowest decoding accuracy and StegaStamp the lowest PSNR.

[Benchmark CSV](results/benchmark.csv) · [Per-image measurements](results/per_image.csv) · [Evaluation protocol](docs/evaluation.md)

## Quick start

**Python package** · For the shared model, install [markforge-ai](https://pypi.org/project/markforge-ai/) with `python -m pip install -U markforge-ai==2.0.0`. If PyPI still lists only 1.0.0, follow the source instructions below. Version 1.0.0 cannot load the v2 checkpoint.

Use Python 3.10 or newer. Install a compatible PyTorch build for your device. The model runs on CPU and CUDA. Extract the [checkpoint archive](weights/README.md) into the project root so that `weights/shared_distilled.pt` exists.

```bash
python -m pip install -r requirements.txt
python tools/verify_weights.py
python infer.py --source examples/test/Robust-Wide.png --target examples/targets/chelsea.png --output runs/first
```

Open `runs/first/Robust-Wide.png`. Each run writes to a new directory and leaves the inputs untouched. Add `--native` to keep the target resolution. The benchmark uses the default 256 × 256 mode.

### Run all examples

```bash
python infer.py --manifest examples/test.csv --output runs/gallery
python evaluate.py --images runs/gallery
```

This reports target PSNR. For bit accuracy, use a matching decoder and the original payload. You can check the released reference PNGs offline with their recorded decoder outputs.

```bash
python evaluate.py --images examples/reference --decoded examples/decoded.csv
python tools/summarize.py
```

The first command checks the ten examples. The second rebuilds the benchmark table from the 1,000 published measurements. See [live decoding and custom images](docs/evaluation.md) for new predictions.
