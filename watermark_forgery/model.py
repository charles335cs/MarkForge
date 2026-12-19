"""Portable inference from a self-contained, tensor-only PyTorch checkpoint."""

from pathlib import Path
from typing import NamedTuple

import torch
from torch import nn

from .adapters import CAP, new_adapter
from .features import Features
from .source import SourceHead, make_rgb, scale_rgb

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
DEFAULT_WEIGHTS = Path("weights/single_full.pt")


class Prediction(NamedTuple):
    image: torch.Tensor
    source_residual: torch.Tensor
    target_delta: torch.Tensor
    route: torch.Tensor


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
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (
            tuple(data.get("methods", ())) != METHODS
            or "stem" not in data
            or len(data.get("adapters", ())) != len(METHODS)
            or len(data.get("gain", ())) != len(METHODS)
        ):
            raise ValueError("Expected a self-contained single_full.pt with ten ordered adapters.")
        self.stem = Features()
        self.stem.load_state_dict(data["stem"], strict=True)
        self.stem.to(device=device, memory_format=torch.channels_last)
        self.source = SourceHead().to(device=device, memory_format=torch.channels_last)
        self.source.load_state_dict(data["source"], strict=True)
        self.adapters = nn.ModuleList([new_adapter(k, device) for k in range(len(METHODS))])
        for i, net in enumerate(self.adapters):
            net.load_state_dict(data["adapters"][i], strict=True)
        self.gain = tuple(float(v) for v in data["gain"])
        self.requires_grad_(False).eval()

    @property
    def device(self):
        return next(self.parameters()).device

    @torch.inference_mode()
    def forward(self, source, target):
        """Return rendered RGB, estimated source signal, pre-rounding target delta, and route IDs."""
        if (
            source.ndim != 4
            or source.shape != target.shape
            or not len(source)
            or source.shape[1:] != (3, 256, 256)
            or source.dtype != torch.uint8
            or target.dtype != torch.uint8
        ):
            raise ValueError("Expected two uint8 tensors of shape [B,3,256,256] with B > 0.")
        y, x = source.to(self.device), target.to(self.device)
        residual, logits = self.source(y, *self.stem(y))
        route = logits.argmax(1)
        delta = torch.empty_like(residual)
        for k in route.unique().tolist():
            ix = torch.where(route == k)[0]
            # Reproduce the precision used at the interface between source and target heads.
            r = self.adapters[k](y[ix], x[ix], residual[ix].half().float())
            delta[ix] = scale_rgb(r, self.gain[k], CAP[k])
        if not (torch.isfinite(delta).all() and torch.isfinite(residual).all()):
            raise FloatingPointError("Non-finite prediction. Check the checkpoint and device.")
        return Prediction(make_rgb(x, delta).byte(), residual, delta, route)
