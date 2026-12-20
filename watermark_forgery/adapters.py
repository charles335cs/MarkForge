"""One continuous image-conditioned adapter. Every sample follows the same operations."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .source import Block, hp, rms, shape4


class ImageCues(nn.Module):
    """Common feature extractor. No adapter selection, class probabilities or method lookup."""

    def __init__(self):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv2d(3, 32, 11, padding=5),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, 11, padding=5),
            nn.Tanh(),
            nn.BatchNorm2d(32),
            nn.Softmax(dim=1),
        )
        self.requires_grad_(False).eval()

    def regions(self, t):
        return self.attention(shape4(t.flip(1).float() / 127.5 - 1)).flatten(2)

    @staticmethod
    def chroma(t):
        r, g, b = t.float().unbind(1)
        u = 0.492 * (b - 0.299 * r - 0.587 * g - 0.114 * b)
        return F.pixel_unshuffle(F.avg_pool2d((u + 128).round()[:, None], 2, 2) * 2, 4)

    @staticmethod
    def wave(grid):
        v, idx = grid[:, 1:].max(1, keepdim=True)
        phase = v.remainder(36) * (math.pi / 18)
        return torch.cat((phase.sin(), phase.cos()), 1), idx + 1

    @staticmethod
    def pooled(v):
        # Aggregate recurring spatial offsets on a fixed grid; no learned weights.
        b, c, h, w = v.shape
        return v.view(b, c, -1, 64).mean(2, True).expand(-1, -1, h * w // 64, -1).reshape_as(v)

    def phase_cues(self, y, x, p):
        src, si = self.wave(self.chroma(y))
        dst, di = self.wave(self.chroma(x))
        u = 0.492 * (
            p[:, 2:3] - (p * p.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]).sum(1, True)
        )
        signal = F.pixel_unshuffle(F.avg_pool2d(u, 2, 2) * 2, 4).gather(1, si)
        evidence = self.pooled(torch.cat((src, signal / 10), 1))
        grid = torch.cat((evidence, dst, torch.ones_like(signal)), 1)
        v = grid.new_zeros((len(x), grid.shape[1], 16, 32, 32))
        v.scatter_(2, di[:, None].expand(-1, grid.shape[1], -1, -1, -1), grid[:, :, None])
        return F.interpolate(F.pixel_shuffle(v.flatten(1, 2), 4), scale_factor=2, mode="nearest")

    def forward(self, y, x, p):
        p = p.float()
        a, b = self.regions(y), self.regions(x)
        # Soft region averages transport a feature, never an RGB image prediction.
        z = p.flatten(2)
        mu = z.mean(2, True)
        pooled = (z - mu) @ a.transpose(1, 2) / a.sum(2).unsqueeze(1).clamp_min(1)
        spatial = (pooled @ b).reshape_as(p)
        return torch.cat((self.phase_cues(y, x, p), spatial), 1)


class SharedAdapter(nn.Module):
    """One CNN with a shared input projection, three residual blocks and one RGB output."""

    def __init__(self, w=96, depth=3):
        super().__init__()
        self.style = nn.Sequential(
            nn.BatchNorm1d(533), nn.Linear(533, 192), nn.SiLU(), nn.Linear(192, depth * w * 2 + 3)
        )
        self.inproj = nn.Sequential(nn.Conv2d(24 * 16, w, 1, bias=False), nn.BatchNorm2d(w))
        self.layers = nn.ModuleList(Block(w) for _ in range(depth))
        self.out = nn.Sequential(nn.Conv2d(w, 48, 1), nn.PixelShuffle(4))

    def forward(self, y, x, p, desc, cues):
        y, x, p = y.float(), x.float(), p.float()
        style = self.style(desc).float()
        gain = 1 + 1.5 * torch.tanh(style[:, :3])
        coeff = style[:, 3:].view(len(y), len(self.layers), 2, -1, 1, 1)
        inputs = torch.cat(
            (
                p / 4,
                (y - 128) / 128,
                (x - 128) / 128,
                (hp(y) / 18).clamp(-4, 4),
                (hp(x) / 18).clamp(-4, 4),
                cues.float(),
            ),
            1,
        )
        h = self.inproj(shape4(F.pixel_unshuffle(inputs, 4)))
        for i, block in enumerate(self.layers):
            s, t = coeff[:, i].to(h.dtype).unbind(1)
            h = block(h * (1 + s) + t)
        return (p * gain[:, :, None, None] + self.out(h).float() * 3).clamp(-40, 40)


def regulate(q, gain):
    # Identical numerical bound for the whole batch.
    d = q * gain
    return d * (7.0 / rms(d)).clamp_max(1)[:, None, None, None]
