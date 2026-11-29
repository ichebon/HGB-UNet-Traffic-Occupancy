"""Evaluate trained models on the CamVid test split: segmentation metrics and traffic occupancy.

    python scripts/evaluate.py --data-root data/camvid-master --ckpt-dir checkpoints --N 15

Writes to --out: segmentation.csv, occupancy_N<N>.csv, occupancy_sensitivity_MAE.csv, coverage.csv.
Models whose best_<key>_camvid.pth is missing are skipped.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hgbunet.constants import ROAD_IDS, OCC_IDS                         # noqa: E402
from hgbunet.data import camvid_split, CamVidDataset, make_loader       # noqa: E402
from hgbunet.metrics import segmentation_metrics                        # noqa: E402
from hgbunet.models import MODELS, build_model, display_name            # noqa: E402
from hgbunet.occupancy import occupancy_percent, occupancy_errors, coverage_leakage  # noqa: E402


@torch.no_grad()
def predict(model, ds, device, batch_size=2):
    model.eval(); out = []
    for imgs, _ in make_loader(ds, batch_size, False):
        out.append(model(imgs.to(device)).argmax(1).cpu().numpy().astype(np.uint8))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--ckpt-dir", default="checkpoints")
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--N", type=int, default=15, help="road dilation (pixels) for occupancy")
    ap.add_argument("--grid", type=int, nargs="*", default=[1, 3, 5, 7, 10, 15, 20])
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    _, _, test_pairs = camvid_split(args.data_root, seed=0)
    test_ds = CamVidDataset(args.data_root, test_pairs)
    gt = np.stack([test_ds[i][1].numpy().astype(np.uint8) for i in range(len(test_ds))])
    grid = sorted(set(args.grid) | {args.N})
    tau_gt = {N: occupancy_percent(gt, N) for N in grid}

    seg_rows, occ_rows, sens = [], [], {}
    for key in args.models:
        path = os.path.join(args.ckpt_dir, f"best_{key}_camvid.pth")
        if not os.path.exists(path):
            print(f"skip {key}: {path} not found"); continue
        model = build_model(key)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False), strict=True)
        pred = predict(model.to(device), test_ds, device)
        name = display_name(key)
        seg_rows.append({"model": name, "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
                         **{k: round(100 * v, 2) for k, v in segmentation_metrics(gt, pred, ROAD_IDS, OCC_IDS).items()}})
        sens[name] = {}
        for N in grid:
            e = occupancy_errors(tau_gt[N], occupancy_percent(pred, N))
            sens[name][f"N={N}"] = round(e["MAE"], 3)
            if N == args.N:
                occ_rows.append({"model": name, **{k: round(v, 4) for k, v in e.items()}})
        print(f"{name:<28} mIoU-11 {seg_rows[-1]['mIoU11']:.2f} | mIoU-31 {seg_rows[-1]['mIoU31']:.2f} | "
              f"occupancy MAE (N={args.N}) {occ_rows[-1]['MAE']:.3f}")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    pd.DataFrame(seg_rows).set_index("model").to_csv(os.path.join(args.out, "segmentation.csv"))
    pd.DataFrame(occ_rows).set_index("model").to_csv(os.path.join(args.out, f"occupancy_N{args.N}.csv"))
    pd.DataFrame(sens).T.to_csv(os.path.join(args.out, "occupancy_sensitivity_MAE.csv"))
    cov = pd.DataFrame([dict(N=N, **dict(zip(("road_user_coverage_%", "pavement_included_%"),
                                             (round(100 * v, 2) for v in coverage_leakage(gt, N)))))
                        for N in grid]).set_index("N")
    cov.to_csv(os.path.join(args.out, "coverage.csv"))
    print(f"Results written to {args.out}/")


if __name__ == "__main__":
    main()
