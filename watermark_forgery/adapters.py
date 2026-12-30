"""Target-aware residual correction with a matched image distortion budget."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def rms(t):
    return t.float().square().mean((1, 2, 3), keepdim=True).clamp_min(1e-8).sqrt()


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8, width),
        )

    def forward(self, t):
        return t + 0.25 * self.layers(t)


class ResidualAdapter(nn.Module):
    def __init__(self, width=48):
        super().__init__()
        self.input = nn.Conv2d(15 * 16, width, 1)
        self.blocks = nn.Sequential(*(Block(width) for _ in range(3)))
        self.output = nn.Conv2d(width, 3 * 16, 1)

    def forward(self, source, target, residual):
        if source.shape != target.shape or source.shape != residual.shape:
            raise ValueError("Expected matching source, target and residual shapes")
        y, x, r = source.float(), target.float(), residual.float()

        def highpass(v):
            return v - F.avg_pool2d(v, 3, 1, 1, count_include_pad=False)

        amplitude = rms(r)
        t = torch.cat(
            (
                (y - 127.5) / 127.5,
                (x - 127.5) / 127.5,
                r / amplitude,
                (highpass(y) / 18).clamp(-4, 4),
                (highpass(x) / 18).clamp(-4, 4),
            ),
            dim=1,
        )
        t = self.blocks(F.silu(self.input(F.pixel_unshuffle(t, 4))))
        correction = F.pixel_shuffle(self.output(t), 4).float().tanh()
        candidate = r + 0.25 * amplitude * correction
        return candidate * (amplitude / rms(candidate))


def rounded(target, residual):
    return (target.float() + residual).clamp(0, 255).round()


def match_budget(target, residual, baseline):
    """Scale the continuous delta to respect the baseline rounded-image error budget."""
    x = target.float()
    budget = (rounded(x, baseline) - x).square().sum((1, 2, 3), keepdim=True)
    low, high = torch.zeros_like(budget), torch.full_like(budget, 2.0)
    for _ in range(14):
        scale = (low + high) / 2
        error = (rounded(x, residual * scale) - x).square().sum((1, 2, 3), keepdim=True)
        low = torch.where(error <= budget, scale, low)
        high = torch.where(error > budget, scale, high)
    return residual * low


def blur(x, size):
    return F.avg_pool2d(x, size, 1, size // 2, count_include_pad=False)


class TargetContext(nn.Module):
    """Refine the residual using the target's frequency bands and local texture."""

    def __init__(self, width=24):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(30, width, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
        )
        self.output = nn.Conv2d(width, 12, 1, bias=False)

    def _maps(self, inputs, bands, residual):
        rho = residual / rms(residual)
        energy = blur(rho.square(), 3).clamp_min(1e-8).sqrt()
        signal = torch.cat((rho.clamp(-4, 4), energy.clamp_max(4)), 1)
        normalization = bands.square().mean((3, 4), keepdim=True).sqrt().clamp_min(1.0)
        cross = ((bands / normalization) * rho[:, None]).clamp(-4, 4).flatten(1, 2)
        color = inputs[:, :3] - inputs[:, :3].mean((2, 3), keepdim=True)
        texture = torch.where(inputs[:, 12:] > 1e-5, inputs[:, 12:], 0.0)
        context = torch.cat((color, inputs[:, 3:12], texture), 1)
        actual = torch.cat((context, signal, cross), 1)
        null = torch.cat((torch.zeros_like(context), signal, torch.zeros_like(cross)), 1)
        hidden = self.features(F.avg_pool2d(torch.cat((actual, null), 0), 4))
        actual_hidden, null_hidden = hidden.chunk(2, 0)
        return self.output(actual_hidden - null_hidden)

    def forward(self, target, residual):
        if target.shape != residual.shape or target.ndim != 4:
            raise ValueError("Expected matching [N,3,H,W] target and residual")
        x, r = target.float(), residual.float()
        a, b, c = [blur(x, k) for k in (3, 7, 15)]
        bands = torch.stack((x - a, a - b, b - c), dim=1)
        texture = blur((x - a).square(), 7).clamp_min(1e-8).sqrt()
        inputs = torch.cat(
            (
                (x - 127.5) / 127.5,
                (bands.flatten(1, 2) / 18).clamp(-4, 4),
                (texture / 18).clamp_max(4),
            ),
            dim=1,
        )
        maps = self._maps(inputs, bands, r)
        maps = F.interpolate(maps, size=r.shape[-2:], mode="bilinear", align_corners=False).tanh()
        gain = maps[:, :3]
        energy = r.square() + 1e-6
        center = (gain * energy).sum((2, 3), keepdim=True) / energy.sum((2, 3), keepdim=True)
        gain = 0.25 * (gain - center)
        coefficients = 0.12 * maps[:, 3:].reshape(-1, 3, 3, *r.shape[-2:])
        normalization = bands.square().mean((3, 4), keepdim=True).sqrt().clamp_min(1.0)
        cancellation = (coefficients * (bands / normalization)).sum(1) / math.sqrt(3)
        amplitude = rms(r)
        change = gain * r + amplitude * cancellation
        change = change * (0.30 * amplitude / rms(change)).clamp_max(1.0)
        candidate = r + change
        return candidate * (amplitude / rms(candidate))
