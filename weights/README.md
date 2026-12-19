# Model weights

Use the **watermark-forgery-weights-v1.zip** asset distributed with this repository. It contains the full inference checkpoint and third-party notices. The Git source archive omits the checkpoint. If `weights/single_full.pt` already exists, go directly to verification.

1. Download [watermark-forgery-weights-v1.zip](https://github.com/charles335cs/MarkForge/releases/download/v1.0.0/watermark-forgery-weights-v1.zip) from [GitHub Releases](https://github.com/charles335cs/MarkForge/releases).
2. Place it in the project root. Extract it there, keeping the `weights/` directory in the archive.
3. Run the following commands from the project root. Skip the first command if you already unpacked the asset.

```bash
python -m zipfile -e watermark-forgery-weights-v1.zip .
python tools/verify_weights.py
```

| File | Value |
| --- | --- |
| Relative path | `weights/single_full.pt` |
| Bytes | 419,431,308 |
| Parameters | 95,402,445 |
| SHA-256 | `8f98d9377954a50c08118d5330e31bf4ead8995b1ae5e8a15d0472da95a56fe4` |

The weights include the DINOv3 feature extractor, the single-image residual estimator, the ten routing options, and their calibration values. No external model download occurs at inference. Use only trusted checkpoints. The loader enforces strict tensor matching and `weights_only=True`.

[Third-party notices](../NOTICE.md) · [DINOv3 agreement](../LICENSES/DINOv3.md) · [中文说明](../README.zh-CN.md)
