"""Target-conditioned residual heads for the ten evaluated methods."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .source import channels, hp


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
        return shift, coeff.squeeze(1).squeeze(-1)

    def forward(self, y, x, r):
        p, k = peak(x)
        shift, _ = self.transfer(self.extract(y, r), p)
        o = torch.zeros((*k.shape, 16), device=k.device)
        o.scatter_(3, k.unsqueeze(-1), shift.clamp(0, 24).unsqueeze(-1))
        q = F.pixel_shuffle(o.view(-1, 32, 32, 16).permute(0, 3, 1, 2), 4)
        return self.rgb * F.interpolate(q, scale_factor=2, mode="nearest")


class RegionHead(nn.Module):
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

    def forward_cached(self, f, x, src, dest):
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
        return r.float() * 2, conf.squeeze(1)

    def forward(self, y, x, f):
        return self.forward_cached(f, x, self.weights(y), self.weights(x))[0]


class StampHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(18 * 16, 96, 1), nn.BatchNorm2d(96), nn.SiLU())
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(96, 96, 3, padding=1),
                    nn.BatchNorm2d(96),
                    nn.SiLU(),
                    nn.Conv2d(96, 96, 3, padding=1),
                    nn.BatchNorm2d(96),
                )
                for _ in range(3)
            ]
        )
        self.out = nn.Conv2d(96, 48, 1)
        nn.init.normal_(self.out.weight, std=0.008)
        nn.init.zeros_(self.out.bias)

    def forward(self, y, x, f, r):
        y = y.float()
        x = x.float()
        z = torch.cat(
            [
                r / 7,
                f.float() / 5,
                (y - 128) / 128,
                (x - 128) / 128,
                hp(y).clamp(-80, 80) / 18,
                hp(x).clamp(-80, 80) / 18,
            ],
            1,
        )
        z = self.enc(F.pixel_unshuffle(z, 4).contiguous(memory_format=torch.channels_last))
        for b in self.blocks:
            z = F.silu(z + b(z))
        out = F.pixel_shuffle(self.out(z).float(), 4) * 6
        return (r + out).clamp(-40, 40)


CAP = (4.25, 4.25, 4.25, 6.0, 4.25, 4.25, 4.25, 7.0, 4.25, 4.25)


class LocalAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(1, 3, 1, 1))
        self.head = nn.Conv2d(12 * 16, 64, 1)
        self.local = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1)
        )
        self.out = nn.Conv2d(64, 48, 1)

    def forward(self, y, x, p):
        p = p.float()
        a = torch.cat(
            (
                p / 4,
                (hp(y.float()) / 18).clamp(-4, 4),
                (x.float() - 128) / 128,
                (hp(x.float()) / 18).clamp(-4, 4),
            ),
            1,
        )
        h = F.silu(self.head(channels(F.pixel_unshuffle(a, 4))))
        r = p * self.gain + F.pixel_shuffle(self.out(h + self.local(h)), 4).float() * 3
        return r.clamp(-32, 32)


class PrintAdapter(StampHead):
    def __init__(self):
        super().__init__()
        self.start = LocalAdapter()

    def forward(self, y, x, p):
        return super().forward(y, x, p, self.start(y, x, p))


def new_adapter(k, device="cuda"):
    cls = {7: PrintAdapter, 3: BlockHead, 8: RegionHead}.get(k, LocalAdapter)
    net = cls().to(device=device)
    if k == 8:
        for m in (net.attention, net.local, net.synth):
            m.to(memory_format=torch.channels_last)
    elif k != 3:
        net.to(memory_format=torch.channels_last)
    return net
