"""Train one model on CamVid (31 classes) with the protocol of the paper.

    python scripts/train.py --data-root data/camvid-master --model UNetSSM

Protocol: random 70/15/15 split (seed 0), 360x480, batch 2, AdamW (lr 1e-4, wd 1e-4), cosine schedule
(T_max = epochs, eta_min 1e-6), 0.5 CE + 0.5 Dice, gradient clipping 1.0, horizontal flip only,
no pretraining, best checkpoint selected on validation mIoU. Resumes automatically from checkpoint_<key>.pt.
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hgbunet.constants import NUM_CLASSES, IGNORE_INDEX            # noqa: E402
from hgbunet.data import camvid_split, CamVidDataset, make_loader  # noqa: E402
from hgbunet.losses import CombinedLoss                            # noqa: E402
from hgbunet.models import MODELS, build_model, display_name       # noqa: E402


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval(); total = 0.0
    conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=device)
    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        out = model(imgs); total += criterion(out, masks).item()
        v = masks != IGNORE_INDEX
        conf += torch.bincount(masks[v] * NUM_CLASSES + out.argmax(1)[v], minlength=NUM_CLASSES ** 2).view(NUM_CLASSES, NUM_CLASSES)
    conf = conf.double(); tp = conf.diag(); d = conf.sum(0) + conf.sum(1) - tp
    iou = torch.where(d > 0, tp / d.clamp(min=1), torch.full_like(tp, float("nan")))
    return total / max(len(loader), 1), float(np.nanmean(iou.cpu().numpy())), float(tp.sum() / conf.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="folder containing 701_StillsRaw_full/ and LabeledApproved_full/")
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.ckpt_dir, exist_ok=True)
    best_path = os.path.join(args.ckpt_dir, f"best_{args.model}_camvid.pth")
    ckpt_path = os.path.join(args.ckpt_dir, f"checkpoint_{args.model}.pt")

    train_pairs, val_pairs, _ = camvid_split(args.data_root, seed=0)     # the split is always seed 0
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    train_ds = CamVidDataset(args.data_root, train_pairs, augment=True)
    val_loader = make_loader(CamVidDataset(args.data_root, val_pairs), args.batch_size, False, args.num_workers)

    model = build_model(args.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = CombinedLoss(NUM_CLASSES, IGNORE_INDEX, alpha=0.5)
    history = {"train_loss": [], "val_loss": [], "val_miou": [], "val_pa": [], "epoch_time_s": []}
    start, best_miou = 1, -1.0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"]); optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        start, history, best_miou = ck["epoch"] + 1, ck["history"], ck["best_miou"]
        print(f"Resuming {display_name(args.model)} at epoch {start}")

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{display_name(args.model)} | {n_params:.2f} M parameters | {len(train_ds)} train / {len(val_pairs)} val | {device}")
    g = torch.Generator(); g.manual_seed(args.seed + start)
    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers, generator=g)
    for epoch in range(start, args.epochs + 1):
        t0 = time.time(); model.train(); tl = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step(); tl += loss.item()
        tl /= max(len(train_loader), 1)
        vl, vm, vp = validate(model, val_loader, criterion, device)
        scheduler.step()
        for k, v in zip(history, (tl, vl, vm, vp, time.time() - t0)):
            history[k].append(v)
        if vm > best_miou:
            best_miou = vm; torch.save(model.state_dict(), best_path)
        torch.save({"epoch": epoch, "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(), "history": history, "best_miou": best_miou}, ckpt_path)
        print(f"ep {epoch:03d} | loss {tl:.4f} | val_loss {vl:.4f} | val_mIoU {vm:.4f} | val_PA {vp:.4f} | {time.time() - t0:.0f}s")
    print(f"Best validation mIoU: {best_miou:.4f} -> {best_path}")


if __name__ == "__main__":
    main()
