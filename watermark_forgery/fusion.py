"""Blind estimation, profile matching and confidence-weighted residual fusion."""

import torch
from torch import nn
from torch.nn import functional as F

from .adapters import rms
from .source import hp, shape4


def unit(x):
    return x / x.float().square().mean((1, 2, 3), keepdim=True).clamp_min(1e-6).sqrt()


class DenoiserBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1)
        )

    def forward(self, x):
        return x + self.seq(x) * 0.35


class BlindDenoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(48, 48, 3, padding=1), DenoiserBlock(48), DenoiserBlock(48)
        )
        self.in2 = nn.Sequential(
            nn.Conv2d(48, 80, 2, stride=2), DenoiserBlock(80), DenoiserBlock(80)
        )
        self.in3 = nn.Sequential(
            nn.Conv2d(80, 112, 2, stride=2),
            DenoiserBlock(112),
            DenoiserBlock(112),
            DenoiserBlock(112),
            nn.Conv2d(112, 320, 1),
            nn.PixelShuffle(2),
        )
        self.out2 = nn.Sequential(
            DenoiserBlock(80), DenoiserBlock(80), nn.Conv2d(80, 192, 1), nn.PixelShuffle(2)
        )
        self.out1 = nn.Sequential(
            DenoiserBlock(48),
            DenoiserBlock(48),
            nn.Conv2d(48, 12, 3, padding=1),
            nn.PixelShuffle(2),
        )

    def forward(self, y):
        y = y.float()
        h = hp(y)
        chrom = h - h.mean(1, True)
        lo = F.avg_pool2d(y, 7, 1, 3, count_include_pad=False)
        a = torch.cat(
            [(y - 127.5) / 127.5, (h / 4).asinh(), (chrom / 1.5).asinh(), ((y - lo) / 8).asinh()], 1
        )
        z = self.stem(shape4(F.pixel_unshuffle(a, 2)))
        b = self.in2(z)
        return self.out1(z + self.out2(b + self.in3(b))).float() * 3

    def estimate(self, image):
        """Average four reflections in the original pixel coordinates."""
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=image.is_cuda and torch.cuda.is_bf16_supported()
        ):
            estimates = [self(image.flip(axes)).flip(axes) for axes in ((), (-1,), (-2,), (-1, -2))]
        prediction = torch.stack(estimates).mean(0)
        return prediction.half().float(), image_statistics(image, prediction)


def image_statistics(y, r):
    """Summarize the generic estimate, high-pass RGB and chroma per image."""

    def sig(t):
        t = t.float()
        a = t.mean((2, 3), keepdim=True)
        t = t - a
        v = t.square().mean((2, 3), keepdim=True).clamp_min(0.00001).sqrt()
        z = t / v
        out = [a.flatten(1).asinh(), v.flatten(1).log(), z.abs().mean((2, 3))]
        for b in [1, 2, 4, 8]:
            pooled = F.avg_pool2d(z, b, b) if b > 1 else z
            out.append((pooled.square().mean((2, 3)) + 0.0001).log())
            u = F.pixel_unshuffle(pooled, 2).flatten(2)
            out.append((u @ u.transpose(1, 2) / u.shape[-1]).flatten(1))
            out.append((u.abs().mean(-1) + 0.002).log())
        c = F.pixel_unshuffle(z, 8).flatten(2)
        out.extend((c.mean(-1), c.square().mean(-1).clamp_min(0.002).log()))
        # Frequency and autocorrelation features are computed per image.
        a = torch.fft.rfft2(z, norm="ortho").abs()[..., :128]
        a = (a + torch.roll(a.flip(2), 1, 2)) * 0.5
        out.append(F.avg_pool2d(a, 16, 16).clamp_min(0.001).log().flatten(1))
        out.append(F.max_pool2d(a, 16, 16).clamp_min(0.001).log().flatten(1))
        for lag in [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 64]:
            out.extend([(z * z.roll(lag, dims=i)).mean((2, 3)) for i in [2, 3]])
        return torch.cat(out, 1)

    fy = hp(y.float())
    ych = fy - fy.mean(1, True)
    return torch.cat([sig(r), sig((ych / 3).asinh()), sig((fy / 6).asinh())], 1)


def residual_statistics(a, b):
    """Compare the shared and generic predictions at multiple pooling scales."""
    z = []
    for h in [1, 2, 4, 8, 16]:
        x, y = [F.avg_pool2d(t, h, h) if h > 1 else t for t in (a, b)]
        for q in [x, x - x.mean(1, True), y, x - y]:
            z.extend(
                [
                    q.abs().mean((2, 3)).clamp_min(0.001).log(),
                    q.square().mean((2, 3)).clamp_min(0.001).log(),
                ]
            )
        x, y = unit(x), unit(y)
        z.extend([(x * y).mean((2, 3)), (x - y).abs().mean((2, 3))])
    return torch.cat(z, 1)


class Profiles(nn.Module):
    """Fixed projections and summary statistics for the nine reference profiles."""

    def __init__(self):
        super().__init__()
        for key, dim in (("image", 5625), ("residual", 683)):
            self.register_buffer(key + "_center", torch.empty(dim))
            self.register_buffer(key + "_scale", torch.empty(dim))
            self.register_buffer(key + "_projection", torch.empty(9, dim).T)
            self.register_buffer(key + "_axes", torch.empty(8, 9).T)
        self.register_buffer("centers", torch.empty(9, 16))
        self.register_buffer("spread", torch.empty(9, 16))
        self.register_buffer("radii", torch.empty(9))
        self.register_buffer("energy", torch.empty(9))

    def project(self, features, key):
        centered = features - getattr(self, key + "_center")
        scaled = (centered / getattr(self, key + "_scale")).clamp(-30, 30)
        return (scaled @ getattr(self, key + "_projection")) @ getattr(self, key + "_axes")

    def forward(self, image_stats, residual_stats):
        embedding = torch.cat(
            (self.project(image_stats, "image"), self.project(residual_stats, "residual")), dim=1
        )
        standardized = (embedding[:, None, :] - self.centers) / self.spread
        distances = standardized.square().mean(2).sqrt() / self.radii
        confidence = torch.sigmoid(14 * (1.04 - distances.min(1).values))
        weights = torch.softmax(-distances * 15, dim=1)
        # CIN has no profile. Preserve its zero column in the energy reduction so
        # floating-point accumulation and pixel rounding match the benchmark.
        weights_full = torch.cat(
            (weights[:, :5], weights.new_zeros(len(weights), 1), weights[:, 5:]), dim=1
        )
        energy_full = torch.cat((self.energy[:5], self.energy.new_zeros(1), self.energy[5:]))
        return weights, confidence, (weights_full @ energy_full)[:, None, None, None]


def fuse(source, target, prediction, generic, weights, confidence, energy, block, region):
    """Combine the two residuals with the spatial estimates activated for this batch."""
    matched = unit(0.8 * unit(prediction) + 0.2 * unit(generic)) * energy
    # The two spatial heads use fixed columns of the checkpoint's compact profile matrix.
    for head, weight in ((block, weights[:, 3]), (region, weights[:, 7])):
        idx = torch.where(weight * confidence > 0.001)[0]
        if not len(idx):
            continue
        spatial = head(source[idx], target[idx], generic[idx]).float().clamp(-32, 32)
        if head is region:
            spatial = unit(spatial) * 1.8
        matched[idx] = torch.lerp(matched[idx], spatial, weight[idx, None, None, None])
    fallback = unit(generic) * (255 * 10 ** (-40 / 20))
    baseline = torch.lerp(fallback, matched, confidence[:, None, None, None])
    return baseline * (7 / rms(baseline)).clamp_max(1)
