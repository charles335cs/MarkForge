"""Portable inference from a self-contained, tensor-only PyTorch checkpoint."""

from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn

from .adapters import ResidualAdapter, TargetContext, match_budget
from .features import Features
from .fusion import BlindDenoiser, Profiles, fuse, residual_statistics
from .source import SharedSource, describe, make_rgb
from .spatial import BlockHead, RegionHead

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
DEFAULT_WEIGHTS = Path("weights/markforge.pt")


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
        self.stem = Features()
        self.source = SharedSource()
        self.denoiser = BlindDenoiser()
        self.profiles = Profiles()
        self.block = BlockHead()
        self.region = RegionHead()
        self.adapter = ResidualAdapter()
        self.context = TargetContext()
        if not isinstance(state, dict) or set(state) != set(dict(self.named_children())):
            raise ValueError("Expected the MarkForge inference checkpoint. See weights/README.md.")
        for name, module in self.named_children():
            module.load_state_dict(state[name], strict=True)
        self.to(device=device)
        for module in (
            self.stem,
            self.source,
            self.denoiser,
            self.region.attention,
            self.region.local,
            self.region.synth,
        ):
            module.to(memory_format=torch.channels_last)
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
        generic, image_stats = self.denoiser.estimate(y)
        ctx, raw, local = self.stem(y)
        descriptor = describe(ctx, raw, local)
        predicted = self.source(y, descriptor, raw, local).half().float()
        stats = torch.cat((residual_statistics(predicted, generic), descriptor), dim=1)
        weights, confidence, energy = self.profiles(image_stats, stats)
        baseline = fuse(
            y, x, predicted, generic, weights, confidence, energy, self.block, self.region
        )
        anchor = self.adapter(y, x, baseline)
        refined = self.context(x, anchor)
        delta = match_budget(x, refined, baseline)
        if not torch.isfinite(delta).all() or not torch.isfinite(predicted).all():
            raise FloatingPointError("Invalid prediction")
        return Prediction(make_rgb(x, delta).byte(), predicted, delta)
