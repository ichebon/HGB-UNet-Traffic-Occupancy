# HGB-UNet for Traffic Occupancy Estimation

**HGB-UNet** (Hybrid Gated Bottleneck UNet) is a UNet whose bottleneck combines two Mamba-inspired gated blocks.
It segments urban road scenes and turns the predicted masks into a **traffic occupancy** estimate:
the share of the visible road surface occupied by road users.

This repository contains the code, the evaluation notebook and the architecture figures for the paper
*"HGB-UNet: Hybrid Gated Bottleneck UNet for Traffic Occupancy Estimation"* (under review).

![HGB-UNet architecture](docs/architecture_overview.png)

---

## Model family

All variants share the same 3-level encoder, decoder, skip connections and 1×1 head; **only the bottleneck changes**.

![Model family](docs/model_family.png)

| Model | Bottleneck (after DoubleConv 256→512, at H/8 × W/8) | Parameters |
|---|---|---|
| UNet (3-level, baseline) | — | 7.70 M |
| **UNet-SSM_B (ours)** | SSM2D | 9.31 M |
| **UNet-Mamba_B (ours)** | VMambaBlock × 2 | 17.28 M |
| **HGB-UNet (ours)** | SSM2D → VMambaBlock × 1 | 14.10 M |

**Bottleneck blocks.** Both blocks are *gated sequence-mixing blocks* in the style of Mamba blocks **without the
selective state-space recurrence** (no hidden state, no A/B/C/Δ parameters), close to the Gated CNN block of MambaOut:

* **SSM2D** — LayerNorm → Linear (C→4C) → [depthwise Conv1D, k = 31, non-causal → GELU] ⊙ σ(gate) → Linear (2C→C) → residual,
  applied to the bottleneck feature map flattened row by row (45 × 60 = 2 700 positions).
* **VMambaBlock** — two gated depthwise Conv1D branches (forward and reversed sequence), concatenation, projection,
  residual, then a feed-forward block with residual.

See [`docs/bottleneck_blocks.png`](docs/bottleneck_blocks.png) and the editable slides
[`docs/HGB-UNet_architecture.pptx`](docs/HGB-UNet_architecture.pptx).

---

## Traffic occupancy

```
tau = U / (R + U)
R = road pixels (Road + LaneMkgsDriv)
U = road-user pixels (Car, SUVPickupTruck, Truck_Bus, Train, OtherMoving, MotorcycleScooter,
    Bicyclist, Pedestrian, Child) lying inside the road dilated by N pixels (3×3 kernel)
```

* A pixel carries a single label, so strict intersection (**N = 0**) always gives τ = 0; a positive buffer is required.
* We use **N = 15** (≈ 3 % of the image width). Results for N ∈ {1, 3, 5, 7, 10, 15, 20} are reported to show sensitivity.
* At N = 15 the dilated road captures part of the road-user area (road-adjacent pixels), not the full footprint of large
  vehicles; `scripts/evaluate.py` writes the coverage table (`coverage.csv`).

Implementation: [`hgbunet/occupancy.py`](hgbunet/occupancy.py).

---

## Results on CamVid (test split, 106 frames)

All models are trained **from scratch** under an identical protocol (see below). Segmentation metrics in %,
occupancy MAE in percentage points (N = 15). GMACs at 360 × 480.

| Model | Params (M) | GMACs | PA | mIoU-11 | mIoU-31 | IoU road users | Occupancy MAE |
|---|---|---|---|---|---|---|---|
| UNet (3-level, baseline) | 7.70 | 97.4 | 93.20 | 77.05 | 54.39 | 85.33 | 0.925 |
| **UNet-SSM_B (ours)** | 9.31 | 101.8 | 93.52 | 77.70 | **56.75** | 86.00 | 0.978 |
| **UNet-Mamba_B (ours)** | 17.28 | 123.3 | 93.31 | 76.59 | 55.06 | 84.79 | 0.903 |
| **HGB-UNet (ours)** | 14.10 | 114.7 | **93.53** | **77.76** | 55.90 | **86.16** | 0.813 |
| SegNet | 24.95 | 88.0 | 91.09 | 68.11 | 42.95 | 77.39 | 1.076 |
| VMambaUNet (re-impl.) | 27.14 | 30.0 | 89.32 | 64.20 | 40.34 | 74.50 | 1.031 |
| DeepLabv3+ (ResNet-18) | 12.34 | 13.0 | 91.29 | 70.19 | 47.85 | 79.87 | 0.898 |
| HRNet-W18 (FPN head) | 13.07 | 19.2 | 89.90 | 66.07 | 43.51 | 75.25 | 0.837 |
| SegFormer-B1 | 13.69 | 10.5 | 91.12 | 69.45 | 45.87 | 80.17 | **0.786** |

mIoU-11 uses the standard 11-class grouping of the 31 predicted classes (no retraining; mapping in
[`hgbunet/constants.py`](hgbunet/constants.py)). VMambaUNet is our re-implementation of the VM-UNet layout with the
gated blocks above (not the original SS2D blocks). Baselines without ImageNet pretraining do not reach their
best reported performance; the comparison measures architectures under the same from-scratch protocol.

---

## Installation

```bash
git clone https://github.com/ichebon/HGB-UNet-Traffic-Occupancy.git
cd HGB-UNet-Traffic-Occupancy
pip install -r requirements.txt
```

## Data

Download CamVid (701 labelled frames, 32 colours = 31 classes + Void) and arrange it as:

```
data/camvid-master/
├── 701_StillsRaw_full/      # f.png
└── LabeledApproved_full/    # f_L.png
```

The split is a fixed random 70/15/15 split with `random.seed(0)` → 490 / 105 / 106 frames
([`hgbunet/data.py`](hgbunet/data.py)). Frames come from video sequences, so neighbouring frames can fall in different
subsets; this is a limitation of the protocol.

## Training

```bash
python scripts/train.py --data-root data/camvid-master --model UNetSSM          # HGB-UNet
python scripts/train.py --data-root data/camvid-master --model UNetSSM2D        # UNet-SSM_B
python scripts/train.py --data-root data/camvid-master --model DeepLabV3Plus_R18
```

Model keys: `UNet`, `UNetSSM2D`, `MambaUNet`, `UNetSSM` (HGB-UNet), `SegNet`, `VMambaUNet`,
`DeepLabV3Plus_R18`, `HRNetW18_FPN`, `SegFormer_B1`.

Protocol: 360 × 480, batch 2, 100 epochs, AdamW (lr 1e-4, weight decay 1e-4), cosine schedule (η_min 1e-6),
0.5 CE + 0.5 Dice, gradient clipping 1.0, horizontal flip only, no pretraining, best checkpoint chosen on validation
mIoU. Training resumes automatically from `checkpoints/checkpoint_<key>.pt`.

## Evaluation

```bash
python scripts/evaluate.py --data-root data/camvid-master --ckpt-dir checkpoints --N 15
python scripts/predict_image.py --image street.png --ckpt checkpoints/best_UNetSSM_camvid.pth --N 15
```

The notebook [`notebooks/CamVid_full_evaluation.ipynb`](notebooks/CamVid_full_evaluation.ipynb) reproduces every table
and figure of the paper (bootstrap confidence intervals, paired comparisons, per-class IoU, dilation sensitivity,
qualitative grids). It expects `camvid-master/` and `camvid_models/` next to it and writes everything to `results_camvid/`.

## Repository structure

```
hgbunet/
├── constants.py       # 31 classes, 11-class grouping, road / road-user classes
├── data.py            # pairing, seed-0 split, dataset
├── losses.py          # CE + Dice
├── metrics.py         # PA, mIoU-31/11, binary IoU, boundary F-score
├── occupancy.py       # occupancy, errors, coverage
└── models/            # UNet family (HGB-UNet), SegNet, VMambaUNet, smp baselines
scripts/               # train.py, evaluate.py, predict_image.py
notebooks/             # full evaluation notebook
docs/                  # architecture figures and slides
```

## Related work

The bottleneck blocks follow the gated design of Mamba-style blocks without the state-space recurrence
(MambaOut; Dauphin et al., gated convolutional networks). Enhancing the UNet bottleneck has also been explored in
Mamba-UNet, LightM-UNet and GBA-Net. Segmentation-based traffic occupancy was studied by Farooq et al. (2021).

## Citation

```bibtex
@article{hgbunet2026,
  title   = {HGB-UNet: Hybrid Gated Bottleneck UNet for Traffic Occupancy Estimation},
  author  = {...},
  journal = {...},
  year    = {2026}
}
```

## License

To be added by the authors.
