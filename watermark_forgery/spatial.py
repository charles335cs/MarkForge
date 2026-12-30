"""Block and attention-based spatial estimates for the target image."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def blocks(x, offset=128.0):
    r, g, b = x.float().unbind(1)
    u = 0.492 * (b - (0.299 * r + 0.587 * g + 0.114 * b))
    u = (u + offset).round() if offset else u
    low = F.avg_pool2d(u[:, None], 2, 2) * 2
    return F.pixel_unshuffle(low, 4).permute(0, 2, 3, 1).reshape(len(x), 16, 64, 16)


def peak(x):
    a, i = blocks(x)[..., 1:].max(-1)
    return a % 36, i + 1


def phase(t):
    a = t * (math.pi / 18)
    return torch.stack([a.sin(), a.cos(), (t - 18) / 18], -1)


class BlockHead(nn.Module):
    """Estimate local chroma shifts on a fixed grid of blocks."""

    def __init__(self):
        super().__init__()
        self.source = nn.Sequential(
            nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        self.target = nn.Sequential(
            nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1)
        )
        self.register_buffer("rgb", torch.tensor([-0.25, -0.49, 0.741])[None, :, None, None])

    def extract(self, y, r):
        s, k = peak(y)
        d = blocks(r, 0)
        loc = d.gather(3, k[:, :, :, None]).squeeze(-1)
        return torch.cat((phase(s), torch.stack([loc, d.amax(3), d.amin(3)], -1) / 18), -1)

    def transfer(self, src, p):
        coeff = self.source(src).mean(1, keepdim=True)
        data = torch.cat([phase(p), coeff.tanh().expand(-1, 16, -1, -1)], -1)
        shift = self.target(data).squeeze(-1) * 18
        return shift

    def forward(self, y, x, r):
        p, k = peak(x)
        shift = self.transfer(self.extract(y, r), p)
        o = torch.zeros((*k.shape, 16), device=k.device)
        o.scatter_(3, k.unsqueeze(-1), shift.clamp(0, 24).unsqueeze(-1))
        q = F.pixel_shuffle(o.view(-1, 32, 32, 16).permute(0, 3, 1, 2), 4)
        return self.rgb * F.interpolate(q, scale_factor=2, mode="nearest")


class RegionHead(nn.Module):
    """Redistribute the generic residual using source and target attention maps."""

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
        self.local = nn.Sequential(
            nn.Conv2d(3, 16, 11, padding=5), nn.BatchNorm2d(16), nn.SiLU(), nn.Conv2d(16, 8, 1)
        )
        self.proj = nn.Sequential(
            nn.BatchNorm1d(8), nn.Conv1d(8, 16, 1), nn.SiLU(), nn.Conv1d(16, 1, 1)
        )
        self.synth = nn.Sequential(
            nn.Conv2d(4, 16, 11, padding=5),
            nn.Tanh(),
            nn.BatchNorm2d(16),
            nn.Conv2d(16, 3, 11, padding=5),
        )

    def weights(self, x):
        return self.attention(
            (x.flip(1).float() / 127.5 - 1).contiguous(memory_format=torch.channels_last)
        )

    def forward(self, y, x, f):
        src, dest = self.weights(y), self.weights(x)
        # Aggregate continuous residual descriptors and redistribute them on target-image regions.
        z = self.local((f.float() / 2).contiguous(memory_format=torch.channels_last))
        pooled = (z.flatten(2) @ src.flatten(2).transpose(1, 2)).float() / src.float().sum((2, 3))[
            :, None, :
        ].clamp_min(1.0)
        conf = self.proj(pooled).float()
        blend = (conf.tanh() @ dest.flatten(2)).float().reshape(len(x), 1, 256, 256)
        r = self.synth(
            torch.cat((x.float() / 127.5 - 1, blend), 1).contiguous(
                memory_format=torch.channels_last
            )
        )
        return r.float() * 2
