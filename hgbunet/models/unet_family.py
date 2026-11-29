"""3-level UNet baseline and the proposed bottleneck family: UNet-SSM_B, UNet-Mamba_B and HGB-UNet.
Weights are compatible with the original checkpoints."""
import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """(Conv3x3 → BN → ReLU) × 2."""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
    def forward(self, x):
        return self.net(x)

class SSM2D(nn.Module):
    """Gated block (no state recurrence): LN → Linear(C→4C) → [non-causal DWConv1D k=31 → GELU] ⊙ σ(gate)
    → Linear(2C→C) → residual (from the LN output). Sequence = feature map flattened row by row."""
    def __init__(self, dim, expansion=2, kernel_size=31, dropout=0.0):
        super().__init__()
        hidden = dim * expansion
        self.norm     = nn.LayerNorm(dim)
        self.in_proj  = nn.Linear(dim, hidden * 2)
        self.dwconv   = nn.Conv1d(hidden, hidden, kernel_size, padding=kernel_size // 2, groups=hidden)
        self.out_proj = nn.Linear(hidden, dim)
        self.drop     = nn.Dropout(dropout)
    def forward(self, x):
        B, C, H, W = x.shape
        s = self.norm(x.permute(0, 2, 3, 1).reshape(B, H * W, C))
        x_m, gate = self.in_proj(s).chunk(2, dim=-1)
        x_m = self.dwconv(x_m.transpose(1, 2)).transpose(1, 2)
        s = s + self.drop(self.out_proj(torch.sigmoid(gate) * F.gelu(x_m)))
        return s.reshape(B, H, W, C).permute(0, 3, 1, 2)

class SSM1D(nn.Module):
    """Branch: GELU(non-causal DWConv1D k=31) ⊙ σ(Linear)."""
    def __init__(self, dim, kernel_size=31):
        super().__init__()
        self.dwconv    = nn.Conv1d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim)
        self.gate_proj = nn.Linear(dim, dim)
    def forward(self, x):
        xc = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        return torch.sigmoid(self.gate_proj(x)) * F.gelu(xc)

class VMambaBlock(nn.Module):
    """LN → Linear(C→2C) → [forward SSM1D | SSM1D on the reversed sequence] → concat → Linear(4C→C) → residual
    → FFN (LN → Linear → GELU → Linear) → residual. No SS2D, no state recurrence."""
    def __init__(self, dim, expansion=2, kernel_size=31, dropout=0.0):
        super().__init__()
        hidden = dim * expansion
        self.norm1, self.in_proj = nn.LayerNorm(dim), nn.Linear(dim, hidden)
        self.scan_fwd, self.scan_bwd = SSM1D(hidden, kernel_size), SSM1D(hidden, kernel_size)
        self.merge, self.drop1 = nn.Linear(hidden * 2, dim), nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, dim), nn.Dropout(dropout))
    def forward(self, x):
        B, C, H, W = x.shape
        s = x.permute(0, 2, 3, 1).reshape(B, H * W, C)
        h = self.in_proj(self.norm1(s))
        s = s + self.drop1(self.merge(torch.cat([self.scan_fwd(h), self.scan_bwd(h.flip(1)).flip(1)], -1)))
        s = s + self.ffn(self.norm2(s))
        return s.reshape(B, H, W, C).permute(0, 3, 1, 2)

class _UNet3(nn.Module):
    """3-level UNet (64-128-256, 512-channel bottleneck at H/8×W/8). Only `bottleneck()` differs between variants."""
    def __init__(self, n_classes):
        super().__init__()
        self.d1 = DoubleConv(3, 64);    self.p1 = nn.MaxPool2d(2)
        self.d2 = DoubleConv(64, 128);  self.p2 = nn.MaxPool2d(2)
        self.d3 = DoubleConv(128, 256); self.p3 = nn.MaxPool2d(2)
        self.mid = DoubleConv(256, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2); self.u3 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2); self.u2 = DoubleConv(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2);  self.u1 = DoubleConv(128, 64)
        self.out = nn.Conv2d(64, n_classes, 1)
    def bottleneck(self, xm):
        return xm
    def forward(self, x):
        x1 = self.d1(x); x2 = self.d2(self.p1(x1)); x3 = self.d3(self.p2(x2))
        xm = self.bottleneck(self.mid(self.p3(x3)))
        y3 = self.u3(torch.cat([self.up3(xm), x3], 1))
        y2 = self.u2(torch.cat([self.up2(y3), x2], 1))
        y1 = self.u1(torch.cat([self.up1(y2), x1], 1))
        return self.out(y1)

class UNet(_UNet3):
    pass

class UNetSSM2D(_UNet3):                      # UNet-SSM_B
    def __init__(self, n_classes):
        super().__init__(n_classes); self.ssm2d = SSM2D(512, 2, 31)
    def bottleneck(self, xm): return self.ssm2d(xm)

class MambaUNet(_UNet3):                      # UNet-Mamba_B
    def __init__(self, n_classes, n_vmamba=2):
        super().__init__(n_classes); self.vmamba = nn.Sequential(*[VMambaBlock(512, 2, 31) for _ in range(n_vmamba)])
    def bottleneck(self, xm): return self.vmamba(xm)

class UNetSSM(_UNet3):                        # HGB-UNet (proposed)
    def __init__(self, n_classes, n_vmamba=1):
        super().__init__(n_classes)
        self.ssm2d  = SSM2D(512, 2, 31)
        self.vmamba = nn.Sequential(*[VMambaBlock(512, 2, 31) for _ in range(n_vmamba)])
    def bottleneck(self, xm): return self.vmamba(self.ssm2d(xm))
