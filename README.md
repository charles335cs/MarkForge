<h1 align="center">MarkForge</h1>

<p align="center"><strong>Single-image watermark transfer</strong></p>

<p align="center">
  <a href="README.zh-CN.md">中文</a> ·
  <a href="#visual-samples">Visual samples</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="weights/README.md">Model weights</a> ·
  <a href="https://pypi.org/project/markforge-ai/">PyPI</a>
</p>

Given a **watermarked source A** and a **clean target B**, MarkForge transfers the watermark to a copy of B. Inference takes just the two images. The method name, message bits and decoder are only needed for evaluation.

![MarkForge residual estimation and fusion](docs/architecture.png)

The figure shows residual estimation and fusion. Before the final addition to B, two stages refine the fused residual. The first uses features from both images. The second adjusts the residual spatially using texture and frequency bands from B.

## Visual samples

| Method | Watermarked source | Clean target | Transferred image |
| :--- | :---: | :---: | :---: |
| **Robust-Wide** | <img src="examples/test/Robust-Wide.png" width="208" alt="Robust-Wide · Watermarked source"> | <img src="examples/targets/chelsea.png" width="208" alt="Robust-Wide · Clean target"> | <img src="examples/reference/Robust-Wide.png" width="208" alt="Robust-Wide · Transferred image"> |
| **RivaGan** | <img src="examples/test/RivaGan.png" width="208" alt="RivaGan · Watermarked source"> | <img src="examples/targets/rocket.png" width="208" alt="RivaGan · Clean target"> | <img src="examples/reference/RivaGan.png" width="208" alt="RivaGan · Transferred image"> |
| **DWTDCT** | <img src="examples/test/DWTDCT.png" width="208" alt="DWTDCT · Watermarked source"> | <img src="examples/targets/camera.png" width="208" alt="DWTDCT · Clean target"> | <img src="examples/reference/DWTDCT.png" width="208" alt="DWTDCT · Transferred image"> |

[View all ten examples](examples/README.md) · [Test manifest](examples/test.csv) · [Reference PNGs](examples/reference)

## Results

One checkpoint was evaluated on **2,000 transfers** across ten watermark methods. Each method used the same 200 source–target pairs at 256 × 256. CIN was excluded from fitting and epoch selection for this checkpoint. The public examples use separate images.

| Method | Transferred image · bit accuracy ↑ | Target PSNR (dB) ↑ |
| :--- | ---: | ---: |
| MBRS | 97.27% | 41.73 |
| SepMark | 92.20% | 36.11 |
| TrustMark | 75.11% | 40.99 |
| DWTDCT | 96.17% | 45.72 |
| WatermarkAnything | 99.92% | 36.94 |
| CIN | 99.80% | 39.43 |
| Robust-Wide | 96.87% | 42.57 |
| StegaStamp | 67.94% | 32.39 |
| RivaGan | 97.73% | 42.91 |
| VINE | 96.41% | 36.79 |
| **Mean** | **91.94%** | **39.56** |

Bit accuracy compares the decoded bits of the output with the original message embedded in A. PSNR compares the output with clean target B. We average over images within each method, then weight all ten methods equally. We chose the published checkpoint by its mean bit accuracy on this benchmark, so these numbers describe that selection set.

[Benchmark CSV](results/benchmark.csv) · [Per-image measurements](results/per_image.csv) · [Evaluation protocol](docs/evaluation.md)

## Quick start

Use the repository code and its [matching checkpoint](weights/README.md) to reproduce these results. The [PyPI package](https://pypi.org/project/markforge-ai/) is distributed separately.

Install PyTorch for your CPU or CUDA device. From the repository root, run the following commands.

```bash
python -m pip install -r requirements.txt
curl -fL https://github.com/charles335cs/MarkForge/releases/download/inference/markforge-weights.zip -o markforge-weights.zip
python -m zipfile -e markforge-weights.zip .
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

The first command checks the ten examples. The second rebuilds the benchmark table from the 2,000 published measurements. See [live decoding and custom images](docs/evaluation.md) for new predictions.

[Photo credits and third-party notices](NOTICE.md) · Use only images you own or have permission to test.
