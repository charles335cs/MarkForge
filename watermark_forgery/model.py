"""Portable inference from a self-contained, tensor-only PyTorch checkpoint."""

from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn

from .adapters import ImageCues, SharedAdapter, regulate
from .features import Features
from .source import SharedSource, describe, make_rgb

# These labels describe the evaluation set only.
METHODS = (
    "MBRS",
    "SepMark",
    "TrustMark",
    "DWTDCT",
    "WatermarkAnything",
    "CIN",
    "Robust-Wide",
    "StegaStamp",
    "RivaGan",
    "VINE",
)
BITS = (256, 128, 100, 64, 32, 30, 64, 56, 32, 100)
DEFAULT_WEIGHTS = Path("weights/shared_distilled.pt")


class Prediction(NamedTuple):
    image: torch.Tensor
    source_residual: torch.Tensor
    target_delta: torch.Tensor


def resolve_device(device):
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type not in {"cpu", "cuda"}:
        raise ValueError("Use CPU or CUDA.")
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Try --device cpu.")
    return dev


class SingleTransfer(nn.Module):
    """One marked source and one independent clean target. Both are uint8 RGB, BCHW."""

    def __init__(self, path=DEFAULT_WEIGHTS, device="auto"):
        super().__init__()
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See weights/README.md for installation.")
        device = resolve_device(device)
        state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if (
            set(state) != {"format", "stem", "source", "cues", "adapter", "gain"}
            or state["format"] != "mf-shared-1"
        ):
            raise ValueError("Expected the MarkForge v2 shared_distilled.pt checkpoint.")
        self.stem = Features()
        self.source = SharedSource()
        self.cues = ImageCues()
        self.adapter = SharedAdapter()
        for name in ("stem", "source", "cues", "adapter"):
            getattr(self, name).load_state_dict(state[name], strict=True)
        self.gain = float(state["gain"])
        self.to(device=device, memory_format=torch.channels_last)
        self.requires_grad_(False).eval()

    @property
    def device(self):
        return next(self.parameters()).device

    @torch.inference_mode()
    def forward(self, source, target):
        """Return the rendered RGB image, source residual and pre-rounding target delta."""
        if (
            source.ndim != 4
            or source.shape != target.shape
            or not len(source)
            or source.shape[1:] != (3, 256, 256)
            or source.dtype != torch.uint8
            or target.dtype != torch.uint8
        ):
            raise ValueError("Expected uint8 RGB batches with identical [B,3,256,256] shapes")
        y, x = source.to(self.device), target.to(self.device)
        ctx, r, local = self.stem(y)
        desc = describe(ctx, r, local)
        residual = self.source(y, desc, r, local)
        p = residual.half().float()
        extra = self.cues(y, x, p).half()
        delta = regulate(self.adapter(y, x, p, desc, extra), self.gain)
        if not torch.isfinite(delta).all() or not torch.isfinite(residual).all():
            raise FloatingPointError("Invalid prediction")
        return Prediction(make_rgb(x, delta).byte(), residual, delta)
