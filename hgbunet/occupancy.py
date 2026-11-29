"""Traffic occupancy from a segmentation mask.

tau = road-user pixels inside the dilated road  /  (road pixels + road-user pixels inside the dilated road)

The road (Road + LaneMkgsDriv) is dilated by N iterations of a 3x3 structuring element. Because each pixel
carries a single label, N = 0 (strict intersection) always gives tau = 0; a positive buffer is required.
"""
import numpy as np
from scipy.ndimage import binary_dilation

from .constants import ROAD_IDS, OCC_IDS, CLASS_NAMES

_K3 = np.ones((3, 3), dtype=bool)


def compute_occupancy(mask, vehicle_ids=OCC_IDS, road_ids=ROAD_IDS, dilation_iterations=15):
    """Returns (tau in [0, 1], {class name: pixels counted})."""
    mask_np = np.squeeze(np.asarray(mask))
    road_mask = np.isin(mask_np, list(road_ids))
    n_road = int(road_mask.sum())
    if n_road > 0 and dilation_iterations > 0:
        zone = binary_dilation(road_mask, structure=_K3, iterations=dilation_iterations)
    else:
        zone = road_mask
    detail, n_users = {}, 0
    for vid in vehicle_ids:
        cnt = int(np.logical_and(mask_np == vid, zone).sum())
        detail[CLASS_NAMES[vid]] = cnt
        n_users += cnt
    total = n_road + n_users
    return (0.0 if total == 0 else n_users / total), detail


def occupancy_percent(masks, N=15, vehicle_ids=OCC_IDS):
    """Occupancy (%) for each mask of an (n, H, W) array."""
    return np.array([100.0 * compute_occupancy(m, vehicle_ids, dilation_iterations=N)[0] for m in masks])


def occupancy_errors(tau_gt, tau_pred):
    e = tau_pred - tau_gt
    r = np.corrcoef(tau_gt, tau_pred)[0, 1] if tau_gt.std() > 0 and tau_pred.std() > 0 else float("nan")
    return dict(MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())), r=float(r))


def coverage_leakage(gt_masks, N, user_ids=OCC_IDS, pavement_ids=None):
    """Share of road-user pixels inside the dilated road, and share of pavement pixels it swallows (GT only)."""
    from .constants import PAVEMENT_IDS
    pavement_ids = PAVEMENT_IDS if pavement_ids is None else pavement_ids
    cn = cd = ln = ld = 0
    for m in gt_masks:
        road = np.isin(m, ROAD_IDS)
        zone = road if N == 0 else binary_dilation(road, _K3, iterations=N)
        users, pave = np.isin(m, user_ids), np.isin(m, pavement_ids)
        cn += (users & zone).sum(); cd += users.sum()
        ln += (pave & zone).sum(); ld += pave.sum()
    return cn / max(cd, 1), ln / max(ld, 1)
