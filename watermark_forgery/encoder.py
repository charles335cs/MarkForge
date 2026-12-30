"""Feature interfaces for Meta's DINOv3 ViT-B/16."""

import torch
from torch import nn
from torch.nn import functional as F

from ._dinov3.models.vision_transformer import DinoVisionTransformer


def build_dino():
    """ViT-B/16 with four storage tokens. All tensors come from the local checkpoint."""
    return DinoVisionTransformer(
        img_size=224,
        patch_size=16,
        in_chans=3,
        pos_embed_rope_base=100,
        pos_embed_rope_normalize_coords="separate",
        pos_embed_rope_rescale_coords=2,
        pos_embed_rope_dtype="fp32",
        embed_dim=768,
        depth=12,
        num_heads=12,
        ffn_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.0,
        layerscale_init=1e-05,
        norm_layer="layernormbf16",
        ffn_layer="mlp",
        ffn_bias=True,
        proj_bias=True,
        n_storage_tokens=4,
        mask_k_bias=True,
    )


class DinoStages(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = build_dino().eval().requires_grad_(False)
        self.register_buffer("mu", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("sd", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])
        # Fold high-frequency and auxiliary input into aligned 16x16 patches.
        self.embed = nn.Sequential(
            nn.Conv2d(364, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.PixelUnshuffle(4),
            nn.Conv2d(768, 768, 1, bias=False),
            nn.BatchNorm2d(768),
        )
        self.taps = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(768), nn.Linear(768, c * r * r))
            for c, r in ((96, 4), (128, 2), (192, 1))
        )

    def forward(self, y, q, aux):
        v = self.vit
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=y.is_cuda and torch.cuda.is_bf16_supported()
        ):
            rgb = (y.float() / 255 - self.mu) / self.sd
            x, (H, W) = v.prepare_tokens_with_masks(rgb)
            a = self.embed(torch.cat([q, aux], dim=1)).flatten(2).transpose(1, 2)
            z = torch.cat([x[:, :5], x[:, 5:] + a], 1)
            rope = v.rope_embed(H=H, W=W)
            outputs = []
            for j, blk in enumerate(v.blocks):
                z = blk(z, rope)
                if j in (3, 7, 11):
                    r = (4, 2, 1)[len(outputs)]
                    f = self.taps[len(outputs)](z[:, 5:])
                    u = F.pixel_shuffle(f.transpose(1, 2).reshape(len(y), -1, H, W), r)
                    outputs.append(u.float().contiguous(memory_format=torch.channels_last))
        return tuple(outputs)
