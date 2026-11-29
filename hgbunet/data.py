"""CamVid loading: image/mask pairing, the fixed random 70/15/15 split (seed 0) and the Dataset."""
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from .constants import CLASSES, IGNORE_INDEX

TRAIN_SIZE = (360, 480)
_COLOR_CODES = {r * 65536 + g * 256 + b: i for i, (_, (r, g, b)) in enumerate(CLASSES)}


def _img_base(name):
    return os.path.splitext(name)[0]


def _mask_base(name):
    n = os.path.splitext(name)[0]
    return n[:-2] if n.endswith("_L") else n


def camvid_split(root, seed=0):
    """Pairs every image with its `_L` mask, shuffles with `random.seed(seed)` and splits 70/15/15.
    With the 701-frame CamVid release this gives 490 / 105 / 106 frames (the split used in the paper)."""
    img_dir = os.path.join(root, "701_StillsRaw_full")
    mask_dir = os.path.join(root, "LabeledApproved_full")
    imgs = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(".png"))
    masks = sorted(f for f in os.listdir(mask_dir) if f.lower().endswith(".png"))
    imgs_map = {_img_base(f): f for f in imgs}
    masks_map = {_mask_base(f): f for f in masks}
    common = [(imgs_map[k], masks_map[k]) for k in imgs_map if k in masks_map]
    random.seed(seed)
    random.shuffle(common)
    n = len(common)
    return common[:int(0.70 * n)], common[int(0.70 * n):int(0.85 * n)], common[int(0.85 * n):]


def rgb_to_ids(msk_np):
    """RGB label image -> class IDs; any colour outside the 31 classes (incl. Void) -> IGNORE_INDEX."""
    code = (msk_np[..., 0].astype(np.int32) << 16) | (msk_np[..., 1].astype(np.int32) << 8) | msk_np[..., 2]
    out = np.full(code.shape, IGNORE_INDEX, np.uint8)
    for c, i in _COLOR_CODES.items():
        out[code == c] = i
    return out


class CamVidDataset(Dataset):
    def __init__(self, root, pairs, size=TRAIN_SIZE, augment=False):
        self.img_dir = os.path.join(root, "701_StillsRaw_full")
        self.mask_dir = os.path.join(root, "LabeledApproved_full")
        self.pairs, self.size, self.augment = pairs, size, augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_name, mask_name = self.pairs[idx]
        img = Image.open(os.path.join(self.img_dir, img_name)).convert("RGB")
        msk = Image.open(os.path.join(self.mask_dir, mask_name)).convert("RGB")
        img = np.array(TF.resize(img, self.size, interpolation=InterpolationMode.BILINEAR))
        msk = np.array(TF.resize(msk, self.size, interpolation=InterpolationMode.NEAREST))
        if self.augment and np.random.rand() < 0.5:          # only augmentation: horizontal flip
            img, msk = np.fliplr(img).copy(), np.fliplr(msk).copy()
        img_t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        return img_t, torch.from_numpy(rgb_to_ids(msk)).long()


def make_loader(ds, batch_size=2, shuffle=False, num_workers=0, generator=None):
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), generator=generator, drop_last=shuffle)
