"""Single source head. All controls are regressions of image features."""

import torch
from torch import nn
from torch.nn import functional as F


def hp(t):
    return t - F.avg_pool2d(t, 3, 1, 1, count_include_pad=False)


def rms(t):
    return t.float().square().mean((1, 2, 3)).clamp_min(1e-8).sqrt()


def shape4(x):
    return x.contiguous(memory_format=torch.channels_last)


def describe(ctx, raw, local):
    loc, r = local.float(), raw.float()
    dims = (2, 3)
    return torch.cat(
        (
            ctx.float(),
            loc.mean(dims),
            loc.abs().mean(dims),
            r.mean(dims),
            r.square().mean(dims).sqrt().log1p(),
            hp(r).abs().mean(dims).log1p(),
        ),
        1,
    )


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
        )

    def forward(self, h):
        return F.silu(h + self.body(h))


class SharedSource(nn.Module):
    def __init__(self, w=96):
        super().__init__()
        self.modulate = nn.Sequential(
            nn.BatchNorm1d(533), nn.Linear(533, 192), nn.SiLU(), nn.Linear(192, 5 + w * 2)
        )
        self.mix = nn.Sequential(
            nn.BatchNorm2d(416), nn.Conv2d(416, w, 1, bias=False), nn.BatchNorm2d(w)
        )
        self.detail = nn.Sequential(Block(w), Block(w), nn.Conv2d(w, 48, 1), nn.PixelShuffle(4))

    def forward(self, y, desc, raw, local):
        pars = self.modulate(desc).float()
        a, b, c, d, e = (0.6 * pars[:, :5].tanh()).view(-1, 5, 1, 1).chunk(5, 1)
        r = raw.float()
        p, early, light = r.split([3, 3, 1], 1)
        base = (1 + a) * p + b * p.mean(1, True) + c * early + d * early.mean(1, True) + e * light
        yf = y.float()
        hi = hp(yf)
        pixel = torch.cat(
            (r, (yf - 128) / 128, (hi / 8).asinh(), ((hi - hi.mean(1, True)) / 2).asinh()), 1
        )
        z = self.mix(shape4(torch.cat((F.pixel_unshuffle(pixel, 4), local.float()), 1)))
        s, t = pars[:, 5:].to(z.dtype).chunk(2, 1)
        z = F.silu(z * (1 + s[:, :, None, None]) + t[:, :, None, None])
        return base + 2 * self.detail(z).float()


def make_rgb(x, delta):
    return (x.float() + delta).clamp(0, 255).round()
