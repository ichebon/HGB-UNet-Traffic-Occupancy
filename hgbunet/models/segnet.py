"""SegNet (Badrinarayanan et al., 2017), VGG-style encoder-decoder."""
import torch
import torch.nn as nn
import torch.nn.functional as F

# ═══════════════════════════════════════════════════════
# SEGNET — VGG-STYLE ENCODER/DECODER
#
# Original architecture: Badrinarayanan et al. (2017).
# Encoder: 5 VGG blocks (Conv+BN+ReLU × 2-3 + MaxPool),
#          the MaxPool indices are stored.
# Decoder: 5 symmetric blocks, upsampling with the stored indices,
#          Conv+BN+ReLU. No skip concatenation.
# Output : Conv1×1 → n_classes
# ═══════════════════════════════════════════════════════

class SegNetBlock(nn.Module):
    """SegNet encoder block: n×(Conv+BN+ReLU) + MaxPool with indices."""
    def __init__(self, in_ch, out_ch, n_convs=2):
        super().__init__()
        layers = []
        for i in range(n_convs):
            layers += [
                nn.Conv2d(in_ch if i == 0 else out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
        self.convs = nn.Sequential(*layers)
        self.pool  = nn.MaxPool2d(2, stride=2, return_indices=True)

    def forward(self, x):
        x = self.convs(x)
        x, idx = self.pool(x)
        return x, idx


class SegNetDecBlock(nn.Module):
    """SegNet decoder block: MaxUnpool with indices + n×(Conv+BN+ReLU)."""
    def __init__(self, in_ch, out_ch, n_convs=2):
        super().__init__()
        self.unpool = nn.MaxUnpool2d(2, stride=2)
        layers = []
        for i in range(n_convs):
            layers += [
                nn.Conv2d(in_ch if i == 0 else out_ch, out_ch, 3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
        self.convs = nn.Sequential(*layers)

    def forward(self, x, idx, output_size):
        x = self.unpool(x, idx, output_size=output_size)
        return self.convs(x)


class SegNet(nn.Module):
    """
    Full SegNet — VGG13-like encoder / symmetric decoder.
    Encoder: 3→64→128→256→512→512  (blocks: 2,2,3,3,3 convs)
    Decoder: 512→512→256→128→64    (symmetric blocks)
    Output : Conv1×1 → n_classes
    """
    def __init__(self, n_classes):
        super().__init__()
        # ── Encoder ────────────────────────────────────
        self.enc1 = SegNetBlock(3,   64,  n_convs=2)
        self.enc2 = SegNetBlock(64,  128, n_convs=2)
        self.enc3 = SegNetBlock(128, 256, n_convs=3)
        self.enc4 = SegNetBlock(256, 512, n_convs=3)
        self.enc5 = SegNetBlock(512, 512, n_convs=3)

        # ── Decoder ────────────────────────────────────
        self.dec5 = SegNetDecBlock(512, 512, n_convs=3)
        self.dec4 = SegNetDecBlock(512, 256, n_convs=3)
        self.dec3 = SegNetDecBlock(256, 128, n_convs=3)
        self.dec2 = SegNetDecBlock(128, 64,  n_convs=2)
        self.dec1 = SegNetDecBlock(64,  64,  n_convs=2)

        # ── Classification head ───────────────────────
        self.out  = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x):
        # Encoder — store size before pooling + indices
        s1 = x.shape
        x, i1 = self.enc1(x)
        s2 = x.shape
        x, i2 = self.enc2(x)
        s3 = x.shape
        x, i3 = self.enc3(x)
        s4 = x.shape
        x, i4 = self.enc4(x)
        s5 = x.shape
        x, i5 = self.enc5(x)

        # Decoder — restore spatial size with the indices
        x = self.dec5(x, i5, output_size=s5)
        x = self.dec4(x, i4, output_size=s4)
        x = self.dec3(x, i3, output_size=s3)
        x = self.dec2(x, i2, output_size=s2)
        x = self.dec1(x, i1, output_size=s1)

        return self.out(x)
