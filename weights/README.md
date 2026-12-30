# Inference weights

[Download markforge-weights.zip](https://github.com/charles335cs/MarkForge/releases/download/inference/markforge-weights.zip) · [Model page](https://github.com/charles335cs/MarkForge/releases/tag/inference) · [中文说明](../README.zh-CN.md#快速开始)

Save the ZIP file in the repository root. Extract and verify it there.

```bash
python -m zipfile -e markforge-weights.zip .
python tools/verify_weights.py
```

The archive includes one self-contained checkpoint and the third-party notices. The checkpoint includes the DINOv3 backbone, shared residual predictor, blind denoiser, reference profiles, spatial heads and both target adaptation stages. Inference runs locally with the same weights for every pair. CIN was excluded during fitting and epoch selection.

| File | Bytes | SHA-256 |
| :--- | ---: | :--- |
| `markforge-weights.zip` | 356,987,241 | `013c65ec6bba6b45ee60103d47cd60989824408deb9171ba5c4c891e04f34bc5` |
| `weights/markforge.pt` | 383,829,444 | `b4e0e21154080da132243b1690a24bf7547ce10926a36376dc040cdb7b0dc09e` |

Use the default path above or pass `--weights` to `infer.py`. Load only trusted checkpoints. The loader uses `weights_only=True` and strict parameter matching.

[Quick start](../README.md#quick-start) · [Evaluation](../docs/evaluation.md) · [Third-party notices](../NOTICE.md)
