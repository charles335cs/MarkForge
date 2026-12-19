"""Single-source identification and residual reconstruction from image features."""

import torch
import torch.nn.functional as F
from torch import nn


def hp(t):
    return t - F.avg_pool2d(t, 3, 1, 1, count_include_pad=False)


def rms(t):
    return t.float().square().mean((1, 2, 3)).clamp_min(1e-8).sqrt()


def make_rgb(x, r):
    return (x.float() + r).clamp(0, 255).round()


def scale_rgb(r, gain, cap):
    t = r * gain
    return t * ((cap / rms(t)).clamp_max(1.0)[:, None, None, None])


def channels(x):
    return x.contiguous(memory_format=torch.channels_last)


def descriptors(ctx, raw, local):
    # Only statistics of the watermarked image and its feature maps are used.
    loc = local.float()
    d = raw.float()
    return torch.cat(
        [
            ctx.float(),
            loc.mean((2, 3)),
            loc.abs().mean((2, 3)),
            d.mean((2, 3)),
            d.square().mean((2, 3)).sqrt().log1p(),
            hp(d).abs().mean((2, 3)).log1p(),
        ],
        1,
    )


def classifier():
    return nn.Sequential(
        nn.BatchNorm1d(192 + 320 + 21),
        nn.Linear(533, 192),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(192, 10),
    )


class DetailBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
        )

    def forward(self, x):
        return F.silu(x + self.body(x))


class Refiner(nn.Module):
    """One RGB residual with type-conditioned channel scales and a spatial correction."""

    def __init__(self, width=96):
        super().__init__()
        self.gates = nn.Embedding(10, 5)
        self.cond = nn.Embedding(10, 2 * width)
        self.mix = nn.Sequential(
            nn.BatchNorm2d(160 + 16 * 16),
            nn.Conv2d(160 + 16 * 16, width, 1, bias=False),
            nn.BatchNorm2d(width),
        )
        self.detail = nn.Sequential(
            DetailBlock(width), DetailBlock(width), nn.Conv2d(width, 48, 1), nn.PixelShuffle(4)
        )
        nn.init.normal_(self.cond.weight, std=0.15)
        nn.init.zeros_(self.gates.weight)
        nn.init.normal_(self.detail[-2].weight, std=0.002)
        nn.init.zeros_(self.detail[-2].bias)

    def forward(self, y, raw, local, method):
        d = raw.float()
        p, early, light = d.split((3, 3, 1), 1)
        a, b, c, e, f = self.gates(method).view(-1, 5, 1, 1).chunk(5, 1)
        rgb = (
            p
            + a * p
            + b * p.mean(1, keepdim=True)
            + c * early
            + e * early.mean(1, keepdim=True)
            + f * light
        )
        yf = y.float()
        hi = hp(yf)
        colors = hi - hi.mean(1, keepdim=True)
        pix = torch.cat([d, (yf - 128.0) / 128, (hi / 8).asinh(), (colors / 2).asinh()], 1)
        cues = F.pixel_unshuffle(pix, 4)
        z = self.mix(channels(torch.cat([cues, local.float()], 1)))
        scale, bias = self.cond(method).to(z.dtype).view(len(y), -1, 1, 1).chunk(2, 1)
        corr = self.detail(F.silu(z * (1 + scale) + bias)).float()
        return rgb + 2.0 * corr


class SourceHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.identify = classifier()
        self.refine = Refiner()

    def forward(self, y, ctx, raw, local):
        logits = self.identify(descriptors(ctx, raw, local))
        p = self.refine(y, raw, local, logits.argmax(1))
        return p, logits
