"""Model registry. Keys are the checkpoint names (best_<key>_camvid.pth); `name` is the name used in the paper."""
import torch.nn as nn
import torch.nn.functional as F

from ..constants import NUM_CLASSES
from .unet_family import UNet, UNetSSM2D, MambaUNet, UNetSSM
from .segnet import SegNet
from .vmamba_unet import VMambaUNet


class PadToMultiple(nn.Module):
    """Reflect-pads H and W to a multiple of 32 (360 -> 384) and crops the output back to the input size."""
    def __init__(self, net, multiple=32):
        super().__init__()
        self.net, self.multiple = net, multiple

    def forward(self, x):
        H, W = x.shape[-2:]
        ph, pw = (-H) % self.multiple, (-W) % self.multiple
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        return self.net(x)[..., :H, :W]


def _smp():
    import segmentation_models_pytorch as smp
    return smp


MODELS = {
    "UNet":              dict(name="UNet (3-level)", ours=False,
                              build=lambda: UNet(NUM_CLASSES)),
    "UNetSSM2D":         dict(name="UNet-SSM_B", ours=True,
                              build=lambda: UNetSSM2D(NUM_CLASSES)),
    "MambaUNet":         dict(name="UNet-Mamba_B", ours=True,
                              build=lambda: MambaUNet(NUM_CLASSES, n_vmamba=2)),
    "UNetSSM":           dict(name="HGB-UNet", ours=True,
                              build=lambda: UNetSSM(NUM_CLASSES, n_vmamba=1)),
    "SegNet":            dict(name="SegNet", ours=False,
                              build=lambda: SegNet(NUM_CLASSES)),
    "VMambaUNet":        dict(name="VMambaUNet (re-impl.)", ours=False,
                              build=lambda: VMambaUNet(NUM_CLASSES, C=64, n_vss_enc=2, n_vss_bot=2, n_vss_dec=2)),
    "DeepLabV3Plus_R18": dict(name="DeepLabv3+ (ResNet-18)", ours=False,
                              build=lambda: PadToMultiple(_smp().DeepLabV3Plus("resnet18", encoder_weights=None, classes=NUM_CLASSES))),
    "HRNetW18_FPN":      dict(name="HRNet-W18 (FPN head)", ours=False,
                              build=lambda: PadToMultiple(_smp().FPN("tu-hrnet_w18", encoder_weights=None, classes=NUM_CLASSES))),
    "SegFormer_B1":      dict(name="SegFormer-B1", ours=False,
                              build=lambda: PadToMultiple(_smp().Segformer("mit_b1", encoder_weights=None, classes=NUM_CLASSES))),
}


def build_model(key):
    return MODELS[key]["build"]()


def display_name(key):
    m = MODELS[key]
    return m["name"] + (" (ours)" if m["ours"] else "")
