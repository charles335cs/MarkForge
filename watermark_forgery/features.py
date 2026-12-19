"""Shared single-image residual estimator. No lookup tables or external networks."""

import torch
import torch.nn.functional as F
from torch import nn


def conv(a, b, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, s, (k - 1) // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = nn.Sequential(
            conv(c, c), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)
        )

    def forward(self, x):
        return F.silu(x + self.layers(x))


def channels(x):
    return x.contiguous(memory_format=torch.channels_last)


def inputs(y):
    # All statistics, including block phase and saturation, are measured directly on Y.
    y = y.float()
    hp = y - F.avg_pool2d(y, 3, 1, 1, count_include_pad=False)
    c = hp - hp.mean(1, keepdim=True)
    q = F.pixel_unshuffle(
        torch.cat(
            (
                y / 127.5 - 1,
                (hp / 10).clamp(-4, 4),
                (c / 3).clamp(-4, 4),
                (hp / 2).tanh(),
                (c / 1.3).tanh(),
            ),
            1,
        ),
        4,
    )
    r, g, b = y.split(1, 1)
    u = ((b - (0.299 * r + 0.587 * g + 0.114 * b).round()) * 0.492 + 128).round()
    uv = F.pixel_unshuffle(u, 2)
    delta = uv - torch.cat((uv[:, :1], uv[:, 2:3], uv[:, 1:2], uv[:, 3:]), 1)
    ll = uv.sum(1, keepdim=True) * 0.5
    blk = F.pixel_unshuffle(ll, 4)
    centered = (blk - blk.mean(1, keepdim=True)).clamp(-25, 25) / 8
    high = (blk - blk.amax(1, keepdim=True)).clamp(-30, 0) / 10
    phase = ((blk - 8) % 18 - 9) / 6
    color = F.pixel_unshuffle(
        torch.cat(
            (
                F.pixel_shuffle(centered, 4),
                F.pixel_shuffle(high, 4),
                F.pixel_shuffle(phase, 4),
                delta.clamp(-12, 12) / 3,
            ),
            1,
        ),
        2,
    )
    # Boundary statistics characterize pixel saturation.
    clip = torch.cat(
        [(y < t).float().mean((2, 3)) for t in (1, 2, 4, 8)]
        + [(y > 255 - t).float().mean((2, 3)) for t in (1, 2, 4, 8)],
        1,
    )
    return channels(torch.cat((q, color), 1)), torch.log1p(1000 * clip)


# A fixed bank of linear filters runs on each source image.
class PatternLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.sizes = (128, 64, 30, 100, 100, 48, 32, 64)
        self.register_buffer("color", torch.zeros(len(self.sizes), 3))
        for key in ["analysis", "synthesis"]:
            self.register_buffer(key, torch.zeros(sum(self.sizes), 128 * 128, dtype=torch.float16))
        self.register_buffer("offset", torch.zeros(len(self.sizes), 128 * 128, dtype=torch.float16))

    def forward(self, y):
        with torch.autocast("cuda", enabled=False):
            y = y.float()
            a = F.avg_pool2d(y, 2, 2)
            z = (self.color @ a.flatten(2)).reshape(len(y), 8, 128, 128)
            h = z - F.avg_pool2d(z, 3, 1, 1, count_include_pad=False)
            v = (h / 5).tanh() * 5

            def hp(t):
                return t - F.avg_pool2d(t, 3, 1, 1, count_include_pad=False)

            v = hp(v)
            dt = torch.float16 if y.is_cuda else torch.float32
            v = v.flatten(2).to(dt)
            patterns = []
            stats = []
            for i, (analysis, synthesis) in enumerate(
                zip(self.analysis.split(self.sizes), self.synthesis.split(self.sizes))
            ):
                u = (v[:, i] @ analysis.to(dt).T).float()
                std = u.square().mean(1, keepdim=True).clamp_min(1e-7).sqrt()
                h = u / std
                stats.extend(
                    [
                        std.log(),
                        h.abs().mean(1, keepdim=True),
                        h.abs().amax(1, keepdim=True),
                        u.mean(1, keepdim=True),
                    ]
                )
                amp = 2.4 if i < 5 else 0.8
                maps = (amp * u).tanh().to(dt) @ synthesis.to(dt)
                patterns.append(maps.float() + self.offset[i].float())
            maps = torch.stack(patterns, 1).reshape(len(y), 8, 128, 128)
            lum = y.mean(1, keepdim=True)
            dx = lum[:, :, :, 1:] - lum[:, :, :, :-1]
            dy = lum[:, :, 1:, :] - lum[:, :, :-1, :]
            h = hp(lum)
            detail = torch.cat(
                [F.pad(dx, (0, 1)), F.pad(dy, (0, 0, 0, 1)), h, (h.abs() - 0.5) * 2], 1
            )
            detail = F.pixel_unshuffle((detail / 2).tanh(), 2)
            features = torch.cat([(maps / 3).asinh(), detail], 1)
            return channels(F.pixel_unshuffle(features, 2)), torch.cat(stats, 1)


class LocalEvidence(nn.Module):
    """Local luminance detail and relationships between channels before pooling."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(48, 48, 1), conv(48, 48), conv(48, 64, 4, 2), Block(64))
        self.proj = nn.Conv2d(64, 96, 1, bias=False)
        self.stat = nn.Sequential(
            nn.BatchNorm1d(192), nn.Linear(192, 128), nn.SiLU(), nn.Linear(128, 192)
        )
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.stat[-1].weight)
        nn.init.zeros_(self.stat[-1].bias)

    def forward(self, y):
        y = y.float()
        lum = y.mean(1, keepdim=True)
        h = lum - F.avg_pool2d(lum, 3, 1, 1, count_include_pad=False)
        z = lum - F.avg_pool2d(lum, 7, 1, 3, count_include_pad=False)
        local = F.avg_pool2d(h.abs(), 5, 1, 2, count_include_pad=False)
        hp = y - F.avg_pool2d(y, 3, 1, 1, count_include_pad=False)
        clip = torch.minimum(y, 255 - y).amin(1, keepdim=True)
        # Differences relative to neighbours. Preserve exact equality in flat regions.
        d = y - F.pad(y[:, :, :, :-1], (1, 0, 0, 0), mode="replicate")
        e = y - F.pad(y[:, :, :-1, :], (0, 0, 1, 0), mode="replicate")

        def relative(t):
            avg = t.mean(1, keepdim=True)
            spread = (t - avg).abs().mean(1, keepdim=True)
            return torch.cat(
                [torch.tanh(avg / 2), 1 / (1 + spread), torch.tanh(avg.abs() / (0.75 + spread))], 1
            )

        a = torch.cat(
            [
                h / (0.8 + local),
                z / (1.5 + local),
                torch.exp(-clip * 0.5),
                torch.tanh((hp - h) * 0.65),
                relative(d),
                relative(e),
            ],
            1,
        ).clamp(-4, 4)
        u = self.stem(channels(F.pixel_unshuffle(a, 2)))
        border = torch.cat(
            [
                u[:, :, :2, :].flatten(2),
                u[:, :, -2:, :].flatten(2),
                u[:, :, :, 0:2].flatten(2),
                u[:, :, :, -2:].flatten(2),
            ],
            2,
        )
        s = torch.cat([u.mean((2, 3)), u.abs().mean((2, 3)), border.mean(2)], 1)
        return self.proj(u), self.stat(s)


def color_cycle(y):
    # Integer RGB <-> YUV round trip with saturation, no external library dependency.
    r, g, b = y.to(torch.int32).chunk(3, 1)
    shr = lambda x: (x + 8192) >> 14
    l = shr(4899 * r + 9617 * g + 1868 * b)
    u = shr(8061 * (b - l)).clamp(-128, 127)
    v = shr(14369 * (r - l)).clamp(-128, 127)
    return torch.cat(
        (l + shr(18678 * v), l + shr(-6472 * u - 9519 * v), l + shr(33292 * u)), 1
    ).clamp(0, 255)


class PrecisionFeatures(nn.Module):
    """Statistics of quantization, saturation and channel equality measured on Y."""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.BatchNorm1d(80), nn.Linear(80, 128), nn.SiLU(), nn.Linear(128, 192)
        )
        self.spatial = nn.Sequential(
            conv(128, 48, 1), conv(48, 48), nn.Conv2d(48, 96, 1, bias=False)
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        nn.init.zeros_(self.spatial[-1].weight)

    def forward(self, y):
        d = color_cycle(y).float() - y.float()
        x = y.float()
        residual = d.abs().amax(1, keepdim=True)
        lo = x.amin(1, keepdim=True)
        hi = 255 - x.amax(1, keepdim=True)
        t = torch.minimum(lo, hi)
        sat = (t == 0).float()
        inner = (t > 0).float()
        miss = (residual > 0).float()
        m = miss * inner
        n = m.sum((2, 3))
        # Ignore sparse, isolated colour-cycle violations without evidence of clipping.
        near = (t <= 4).float()
        expected = n * (inner * near).sum((2, 3)) / inner.sum((2, 3)).clamp_min(1)
        excess = (m * near).sum((2, 3)) - expected
        dense = (m * (F.avg_pool2d(m, 5, 1, 2) > 0.15)).sum((2, 3))
        isolated = ((n <= 128) & (excess < 2.8 * torch.sqrt(1 + expected)) & (dense < 4))[
            :, :, None, None
        ]
        miss = miss * (1 - inner * isolated)
        m = miss * inner
        n = m.sum((2, 3))
        feats = [torch.log1p(n), torch.exp(-n), 1 / (n + 1), torch.log1p((m * (t > 3)).sum((2, 3)))]
        for j in (0, 1, 2, 3, 4, 6):
            near = t <= j
            count = near.sum((2, 3)).float()
            bad = (near * miss).sum((2, 3))
            rest = (~near * miss).sum((2, 3))
            feats.extend(
                [torch.log1p(count), torch.log1p(bad), torch.log1p(rest), bad / (1 + count)]
            )
        for v in (x, 255 - x):
            for j in (0, 1, 2, 3, 4):
                count = (v == j).sum((2, 3)).float()
                feats.append(torch.log1p(count))
        for a in (lo, hi):
            z = torch.cat([(a == j).sum((2, 3)).float() for j in range(8)], 1)
            feats.append(torch.log1p(z) - torch.log1p(z.mean(1, keepdim=True)))
        for ax in (-1, -2):
            diff = x - x.roll(1, ax)
            same = diff.amax(1, keepdim=True) == diff.amin(1, keepdim=True)
            feats.append(
                torch.log1p(
                    torch.cat(
                        [(same & (diff[:, :1].abs() == j)).sum((2, 3)).float() for j in (0, 1, 2)],
                        1,
                    )
                )
            )
        context = self.mlp(torch.cat(feats, 1))
        spatial = torch.cat(
            [d.clamp(-2, 2), m, sat, (lo < 3).float(), (hi < 3).float(), residual.clamp(0, 2)], 1
        )
        return self.spatial(channels(F.pixel_unshuffle(spatial, 4))), context


class Luminance(nn.Module):
    # High-pass luminance features. Latent channels have no bit labels.
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(conv(64, 64, 3), Block(64), conv(64, 96, 4, 2), Block(96))
        self.encode = nn.Sequential(conv(96, 160, 4, 2), Block(160), Block(160), conv(160, 256, 1))
        self.bits = nn.Sequential(nn.BatchNorm1d(256), nn.Linear(256, 256))
        self.cond = nn.Linear(256, 192, bias=False)
        self.synth = nn.Sequential(
            Block(96), Block(96), nn.Conv2d(96, 64, 3, padding=1), nn.PixelShuffle(8)
        )
        self.context = nn.Sequential(nn.BatchNorm1d(256), nn.Linear(256, 192))
        self.gate = nn.Sequential(nn.Linear(192, 1))
        self.spatial = nn.Sequential(
            nn.Conv2d(96, 128, 1),
            nn.PixelShuffle(2),
            conv(32, 48),
            nn.Conv2d(48, 96, 1, bias=False),
        )
        for layer in (self.context[-1], self.gate[-1], self.spatial[-1]):
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, y):
        x = y.float()
        l = x.mean(1, keepdim=True)
        hp = l - F.avg_pool2d(l, 3, 1, 1, count_include_pad=False)
        amp = F.avg_pool2d(hp.abs(), 5, 1, 2, count_include_pad=False)
        local = torch.cat([(hp / 4).tanh(), hp / (amp + 1.5), torch.log1p(amp), l / 128 - 1], 1)
        g = self.local(channels(F.pixel_unshuffle(local, 4)))
        pooled = self.encode(g).float().mean((2, 3))
        logits = self.bits(pooled).float()
        code = (logits * 0.65).tanh()
        scale, bias = self.cond(code).chunk(2, 1)
        h = g * (1 + scale[:, :, None, None]) + bias[:, :, None, None]
        delta = self.synth(h).float() * 2
        return self.context(pooled), self.spatial(h), delta


class LayerExchange(nn.Module):
    # Both directions use the same image. Local masks and channel gates are learned.
    def __init__(self):
        super().__init__()
        self.early = nn.Sequential(conv(96, 64, 1), Block(64))
        self.late = nn.Sequential(conv(96, 64, 1), Block(64))
        self.film = nn.Linear(192, 256)
        self.mix = nn.Sequential(conv(192, 64, 1), nn.Conv2d(64, 128, 3, padding=1))
        self.first_update = nn.Sequential(conv(128, 64, 1), Block(64))
        self.last_update = nn.Sequential(conv(128, 64, 1), Block(64))
        # Transform a signed comparison of the learned late and early image features.
        self.contrast = nn.Sequential(
            conv(128, 64, 1), Block(64), Block(64), nn.Conv2d(64, 96, 1, bias=False)
        )
        nn.init.zeros_(self.contrast[-1].weight)
        self.feedback = nn.Conv2d(64, 96, 1, bias=False)
        self.context = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 192))
        self.channel = nn.Linear(192, 128)
        for layer in [self.feedback, self.context[-1]]:
            nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        self.cross = True

    def forward(self, a, h, ctx):
        s, e, t, l = self.film(ctx)[:, :, None, None].chunk(4, 1)
        f = self.early(a) * (1 + s) + e
        g = self.late(h) * (1 + t) + l
        gates = self.mix(torch.cat([f, g, (f - g).abs()], 1)) + self.channel(ctx)[:, :, None, None]
        m, n = gates.sigmoid().chunk(2, 1)
        f = f + self.first_update(torch.cat([f, m * g], 1))
        g = g + self.last_update(torch.cat([g, n * f if self.cross else torch.zeros_like(f)], 1))
        z = torch.cat([g.mean((2, 3)), g.abs().mean((2, 3))], 1)
        contrast = self.contrast(torch.cat([g - f, g * f], 1))
        return h + self.feedback(g) + contrast, ctx + self.context(z), f


class Features(nn.Module):
    def __init__(self):
        super().__init__()
        self.rescale = nn.Sequential(nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 192))
        nn.init.zeros_(self.rescale[-1].weight)
        nn.init.zeros_(self.rescale[-1].bias)
        self.exchange = LayerExchange()
        self.light = Luminance()
        self.pattern = PatternLayer()
        self.texture = LocalEvidence()
        self.precision = PrecisionFeatures()
        self.front = nn.Sequential(Block(64), nn.Conv2d(64, 48, 3, padding=1), nn.PixelShuffle(4))
        self.detail = nn.Sequential(conv(96, 96, 1), Block(96), nn.Conv2d(96, 96, 1, bias=False))
        self.signal = nn.Sequential(
            nn.BatchNorm1d(32), nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 192)
        )
        from .encoder import DinoStages

        self.encoder = DinoStages()
        self.pool = nn.Sequential(
            nn.BatchNorm1d(408), nn.Linear(408, 192), nn.BatchNorm1d(192), nn.SiLU()
        )
        self.film = nn.Linear(192, 2 * (96 + 128 + 192))
        self.up1 = nn.Sequential(Block(192), conv(192, 512, 1), nn.PixelShuffle(2))
        self.up2 = nn.Sequential(Block(128), Block(128), conv(128, 384, 1), nn.PixelShuffle(2))
        self.out = nn.Sequential(
            Block(96), Block(96), nn.Conv2d(96, 48, 3, padding=1), nn.PixelShuffle(4)
        )
        nn.init.normal_(self.out[-2].weight, std=0.002)
        nn.init.zeros_(self.out[-2].bias)

    @staticmethod
    def mod(x, params):
        scale, bias = params.chunk(2, 1)
        return x * (1 + scale[:, :, None, None]) + bias[:, :, None, None]

    @torch.no_grad()
    def forward(self, y):
        assert y.shape[1:] == (3, 256, 256) and y.dtype == torch.uint8
        q, cl = inputs(y)
        detail, signal = self.pattern(y)
        texture, stats = self.texture(y)
        phase, quant = self.precision(y)
        aux = self.detail(detail) + texture + phase
        a, b, z = self.encoder(y, q, aux)
        a = a + aux
        ctx = (
            self.pool(torch.cat([z.mean((2, 3)), z.abs().mean((2, 3)), cl], 1))
            + self.signal(signal)
            + stats
            + quant
        )
        cue, local, intensity = self.light(y)
        ctx = ctx + cue
        ga, gb, gz = self.film(ctx).split([192, 256, 384], 1)
        h = self.up1(self.mod(z, gz)) + self.mod(b, gb)
        h = self.up2(h) + self.mod(a, ga)
        h, ctx, early = self.exchange(a + local, h + local, ctx)
        da, db = self.rescale(ctx).chunk(2, 1)
        h = h * (1 + da[:, :, None, None]) + db[:, :, None, None]
        raw = self.out(h).float() * 3 + self.light.gate(ctx).float()[:, :, None, None] * intensity
        auxrgb = self.front(early.float()).float() * 3
        # Preserve dense decoder activations and separate image features, all from one image.
        return (
            ctx.float(),
            torch.cat([raw, auxrgb, intensity], 1).half(),
            torch.cat([h, early], 1).half(),
        )
