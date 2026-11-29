"""Segment one image and print its traffic occupancy.

    python scripts/predict_image.py --image street.png --ckpt checkpoints/best_UNetSSM_camvid.pth --N 15
"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hgbunet.constants import PALETTE                 # noqa: E402
from hgbunet.data import TRAIN_SIZE                   # noqa: E402
from hgbunet.models import MODELS, build_model        # noqa: E402
from hgbunet.occupancy import compute_occupancy       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default="UNetSSM", choices=list(MODELS))
    ap.add_argument("--N", type=int, default=15)
    ap.add_argument("--out", default="prediction.png")
    args = ap.parse_args()
    model = build_model(args.model)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=False), strict=True)
    model.eval()
    img = TF.resize(Image.open(args.image).convert("RGB"), TRAIN_SIZE, interpolation=InterpolationMode.BILINEAR)
    x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    with torch.no_grad():
        mask = model(x).argmax(1)[0].numpy().astype(np.uint8)
    tau, detail = compute_occupancy(mask, dilation_iterations=args.N)
    Image.fromarray(PALETTE[mask]).save(args.out)
    print(f"Occupancy (N={args.N}): {100 * tau:.2f} %  | counted pixels: { {k: v for k, v in detail.items() if v} }")
    print(f"Coloured mask saved to {args.out}")


if __name__ == "__main__":
    main()
