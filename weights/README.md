# Model weights

Use the **markforge-weights-v2.zip** asset distributed with this repository. It contains the full inference checkpoint and third-party notices. The Git source archive omits the checkpoint. If `weights/shared_distilled.pt` already exists, go directly to verification.

1. Download [markforge-weights-v2.zip](https://github.com/charles335cs/MarkForge/releases/download/v2.0.0/markforge-weights-v2.zip) from [GitHub Releases](https://github.com/charles335cs/MarkForge/releases).
2. Place it in the project root. Extract it there, keeping the `weights/` directory in the archive.
3. Run the following commands from the project root. Skip the first command if you already unpacked the asset.

```bash
python -m zipfile -e markforge-weights-v2.zip .
python tools/verify_weights.py
```

| File | Value |
| --- | --- |
| Relative path | `weights/shared_distilled.pt` |
| Bytes | 417,485,676 |
| Parameters | 94,924,013 |
| Archive SHA-256 | `5a88033403fb73f33a0f8de92da11aa53f47559c4dd1d7314f86682fe596090a` |
| Checkpoint SHA-256 | `4b6d5c73d8831fbfdbe0663c8860c2c354394cf64cd7c3cf8e480993a1026e40` |

The v2 checkpoint contains the DINOv3 feature extractor, a shared residual predictor, regional attention weights and a shared target adapter. All ten methods use the same parameters. The v1 checkpoint format is incompatible with v2. No external model download occurs at inference. Use only trusted checkpoints. The loader enforces strict tensor matching and `weights_only=True`.

[Quick start](../README.md#quick-start) · [中文说明](../README.zh-CN.md)
