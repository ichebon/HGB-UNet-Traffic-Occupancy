"""VMambaUNet: our re-implementation of the VM-UNet layout with the gated blocks of this repository (no SS2D)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet_family import VMambaBlock

# ═══════════════════════════════════════════════════════
# VMAMBA-UNET — FULL ENCODER/DECODER (our re-implementation of the VM-UNet layout,
# built with the gated blocks of this repository, no SS2D)
#
#   Encoder   : Patch Partition → 3 levels of VSS blocks × 2 + Patch Merging
#   Bottleneck: H/32 × W/32 × 8C with VSS block × 1 + VSS block × 1
#   Decoder   : 3 levels of VSS blocks × 2 + Patch Expanding + skip connections
#   Output    : linear projection → H×W×classes
#
# Dimensions (C=96 by default):
#   Enc1 : H/4  × W/4  × C      Dec1 : H/4  × W/4  × C
#   Enc2 : H/8  × W/8  × 2C     Dec2 : H/8  × W/8  × 2C
#   Enc3 : H/16 × W/16 × 4C     Dec3 : H/16 × W/16 × 4C
#   Bot  : H/32 × W/32 × 8C
# ═══════════════════════════════════════════════════════

class PatchPartition(nn.Module):
    """Patch Partition + Linear Embedding : (B,3,H,W) → (B, C, H/4, W/4)."""
    def __init__(self, in_ch=3, embed_dim=96, patch_size=4):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)                           # [B, C, H/4, W/4]
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1).reshape(B, H*W, C)
        x = self.norm(x)
        return x.reshape(B, H, W, C).permute(0, 3, 1, 2)  # [B, C, H/4, W/4]


class PatchMerging(nn.Module):
    """Patch Merging: halves the resolution and doubles the channels.
    Pads first if H or W is odd (avoids size-mismatch errors).
    """
    def __init__(self, in_ch):
        super().__init__()
        self.norm   = nn.LayerNorm(4 * in_ch)
        self.linear = nn.Linear(4 * in_ch, 2 * in_ch, bias=False)

    def forward(self, x):
        B, C, H, W = x.shape
        # Pad so that H and W are even
        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))   # (left,right,top,bottom)
        _, _, H2, W2 = x.shape

        # [B, C, H, W] → [B, H, W, C]
        x = x.permute(0, 2, 3, 1)
        # 2× downsampling by concatenating the 4 quadrants
        x0 = x[:, 0::2, 0::2, :]   # [B, H/2, W/2, C]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x  = torch.cat([x0, x1, x2, x3], dim=-1)  # [B, H/2, W/2, 4C]
        B2, Hh, Ww, _ = x.shape
        x = self.norm(x.reshape(B2, -1, 4*C)).reshape(B2, Hh, Ww, -1)
        x = self.linear(x)                          # [B, H/2, W/2, 2C]
        return x.permute(0, 3, 1, 2)               # [B, 2C, H/2, W/2]


class PatchExpanding(nn.Module):
    """Patch Expanding: doubles the resolution and halves the channels."""
    def __init__(self, in_ch):
        super().__init__()
        self.expand = nn.Linear(in_ch, 2 * in_ch, bias=False)
        self.norm   = nn.LayerNorm(in_ch // 2)

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1).reshape(B, H*W, C)
        x = self.expand(x)                          # [B, H*W, 2C]
        x = x.reshape(B, H, W, 2*C)
        # pixel-shuffle : [B, H, W, 2C] → [B, 2H, 2W, C/2]
        x = x.reshape(B, H, W, 2, 2, C // 2)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, 2*H, 2*W, C // 2)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)               # [B, C/2, 2H, 2W]


class VSSStage(nn.Module):
    """Sequence of n VMambaBlock blocks."""
    def __init__(self, dim, n_blocks=2, expansion=2, kernel_size=31, dropout=0.0):
        super().__init__()
        self.blocks = nn.Sequential(
            *[VMambaBlock(dim=dim, expansion=expansion,
                          kernel_size=kernel_size, dropout=dropout)
              for _ in range(n_blocks)]
        )

    def forward(self, x):
        return self.blocks(x)


class VMambaUNet(nn.Module):
    """
    Full VMamba-UNet (re-implementation):
    Encoder with VSS blocks + Patch Merging at each level,
    VSS bottleneck × 2, decoder with Patch Expanding + VSS blocks,
    skip connections at each resolution.

    Parameters: n_classes : number of classes
        C          : base dimension (embed_dim), default 96
        n_vss_enc  : VSS blocks per encoder level (default 2)
        n_vss_bot  : VSS blocks in the bottleneck (default 2)
        n_vss_dec  : VSS blocks per decoder level (default 2)
    """
    def __init__(self, n_classes, C=96, n_vss_enc=2, n_vss_bot=2, n_vss_dec=2,
                 expansion=2, kernel_size=31, dropout=0.0):
        super().__init__()
        # ── Encoder ───────────────────────────────────────
        # H×W×3  →  H/4×W/4×C
        self.patch_partition = PatchPartition(in_ch=3, embed_dim=C, patch_size=4)

        # Level 1: H/4×W/4×C → VSS×2 → Patch Merging → H/8×W/8×2C
        self.enc_stage1   = VSSStage(C,    n_vss_enc, expansion, kernel_size, dropout)
        self.patch_merge1 = PatchMerging(C)

        # Level 2: H/8×W/8×2C → VSS×2 → Patch Merging → H/16×W/16×4C
        self.enc_stage2   = VSSStage(2*C,  n_vss_enc, expansion, kernel_size, dropout)
        self.patch_merge2 = PatchMerging(2*C)

        # Level 3: H/16×W/16×4C → VSS×2 → Patch Merging → H/32×W/32×8C
        self.enc_stage3   = VSSStage(4*C,  n_vss_enc, expansion, kernel_size, dropout)
        self.patch_merge3 = PatchMerging(4*C)

        # ── Bottleneck ─────────────────────────────────────
        # H/32×W/32×8C → VSS×1 → VSS×1
        self.bottleneck = VSSStage(8*C, n_vss_bot, expansion, kernel_size, dropout)

        # ── Decoder ────────────────────────────────────────
        # Level 3: Patch Expanding H/32→H/16, concat skip, VSS×2
        self.patch_expand3 = PatchExpanding(8*C)   # 8C → 4C, ×2 resolution
        self.skip_proj3    = nn.Conv2d(4*C, 4*C, 1) if True else None  # skip align
        self.dec_stage3    = VSSStage(8*C, n_vss_dec, expansion, kernel_size, dropout)
        self.dec_reduce3   = nn.Conv2d(8*C, 4*C, 1)

        # Level 2: Patch Expanding H/16→H/8, concat skip, VSS×2
        self.patch_expand2 = PatchExpanding(4*C)   # 4C → 2C
        self.dec_stage2    = VSSStage(4*C, n_vss_dec, expansion, kernel_size, dropout)
        self.dec_reduce2   = nn.Conv2d(4*C, 2*C, 1)

        # Level 1: Patch Expanding H/8→H/4, concat skip, VSS×2
        self.patch_expand1 = PatchExpanding(2*C)   # 2C → C
        self.dec_stage1    = VSSStage(2*C, n_vss_dec, expansion, kernel_size, dropout)
        self.dec_reduce1   = nn.Conv2d(2*C, C, 1)

        # ── Linear projection (classification head) ──────
        self.final_up   = nn.ConvTranspose2d(C, C, kernel_size=4, stride=4)
        self.final_norm = nn.BatchNorm2d(C)
        self.final_proj = nn.Conv2d(C, n_classes, kernel_size=1)

    def forward(self, x):
        B, _, H, W = x.shape

        # ── Encoder ───────────────────────────────────────
        # Patch Partition + Linear Embedding
        e0 = self.patch_partition(x)          # [B, C, H/4, W/4]

        # Stage 1
        e1 = self.enc_stage1(e0)              # [B, C, H/4, W/4]
        e1m = self.patch_merge1(e1)           # [B, 2C, H/8, W/8]

        # Stage 2
        e2 = self.enc_stage2(e1m)             # [B, 2C, H/8, W/8]
        e2m = self.patch_merge2(e2)           # [B, 4C, H/16, W/16]

        # Stage 3
        e3 = self.enc_stage3(e2m)             # [B, 4C, H/16, W/16]
        e3m = self.patch_merge3(e3)           # [B, 8C, H/32, W/32]

        # ── Bottleneck ─────────────────────────────────────
        bot = self.bottleneck(e3m)            # [B, 8C, H/32, W/32]

        # ── Decoder ────────────────────────────────────────
        # Level 3
        d3 = self.patch_expand3(bot)          # [B, 4C, H/16, W/16]
        if d3.shape[2:] != e3.shape[2:]:
            e3 = F.interpolate(e3, size=d3.shape[2:], mode='bilinear', align_corners=False)
        d3 = torch.cat([d3, e3], dim=1)       # [B, 8C, H/16, W/16] + skip
        d3 = self.dec_stage3(d3)              # [B, 8C, H/16, W/16]
        d3 = self.dec_reduce3(d3)             # [B, 4C, H/16, W/16]

        # Level 2
        d2 = self.patch_expand2(d3)           # [B, 2C, H/8, W/8]
        if d2.shape[2:] != e2.shape[2:]:
            e2 = F.interpolate(e2, size=d2.shape[2:], mode='bilinear', align_corners=False)
        d2 = torch.cat([d2, e2], dim=1)       # [B, 4C, H/8, W/8] + skip
        d2 = self.dec_stage2(d2)              # [B, 4C, H/8, W/8]
        d2 = self.dec_reduce2(d2)             # [B, 2C, H/8, W/8]

        # Level 1
        d1 = self.patch_expand1(d2)           # [B, C, H/4, W/4]
        if d1.shape[2:] != e1.shape[2:]:
            e1 = F.interpolate(e1, size=d1.shape[2:], mode='bilinear', align_corners=False)
        d1 = torch.cat([d1, e1], dim=1)       # [B, 2C, H/4, W/4] + skip
        d1 = self.dec_stage1(d1)              # [B, 2C, H/4, W/4]
        d1 = self.dec_reduce1(d1)             # [B, C, H/4, W/4]

        # ── Linear Projection ─────────────────────────────
        out = self.final_up(d1)               # [B, C, 384, 480]
        out = self.final_norm(out)
        # Interpolate to original input size (H, W) if it differs
        if out.shape[2:] != (H, W):
            out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)
        out = self.final_proj(out)            # [B, n_classes, H, W]
        return out
