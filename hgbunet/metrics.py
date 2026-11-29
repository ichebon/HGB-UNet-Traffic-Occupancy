"""Segmentation metrics: confusion matrices, PA, mIoU (31 and 11 classes), binary IoU, boundary F-score."""
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

from .constants import NUM_CLASSES, LUT11_GT, LUT11_PRED


def confusion_per_image(gt, pred, n_cls=NUM_CLASSES):
    out = np.zeros((len(gt), n_cls, n_cls), np.int64)
    for i in range(len(gt)):
        v = gt[i] != 255
        out[i] = np.bincount(n_cls * gt[i][v].astype(np.int64) + pred[i][v], minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    return out


def iou_from_conf(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    d = cm.sum(-2) + cm.sum(-1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 0, tp / d, np.nan)


def binary_iou(gt, pred, ids):
    v = gt != 255
    g, p = np.isin(gt, ids) & v, np.isin(pred, ids) & v
    return (g & p).sum() / max((g | p).sum(), 1)


def _boundary(b):
    return b & ~binary_erosion(b, structure=np.ones((3, 3), bool), border_value=1)


def boundary_f1(gt, pred, ids, tol=5):
    """Boundary F-score (Csurka et al., 2013), accumulated over the set; tol = 0.75% of the 600-px diagonal."""
    mp = n_p = mg = n_g = 0
    for g_img, p_img in zip(gt, pred):
        v = g_img != 255
        bg, bp = _boundary(np.isin(g_img, ids)) & v, _boundary(np.isin(p_img, ids)) & v
        if bg.any():
            mp += (distance_transform_edt(~bg)[bp] <= tol).sum()
        if bp.any():
            mg += (distance_transform_edt(~bp)[bg] <= tol).sum()
        n_p += bp.sum(); n_g += bg.sum()
    P, R = mp / max(n_p, 1), mg / max(n_g, 1)
    return 2 * P * R / max(P + R, 1e-12)


def segmentation_metrics(gt, pred, road_ids, user_ids):
    cm = confusion_per_image(gt, pred).sum(0)
    cm11 = confusion_per_image(LUT11_GT[gt], LUT11_PRED[pred], 12).sum(0)
    return dict(PA=float(np.trace(cm) / cm.sum()),
                mIoU11=float(np.nanmean(iou_from_conf(cm11)[:11])),
                mIoU31=float(np.nanmean(iou_from_conf(cm))),
                IoU_road=float(binary_iou(gt, pred, road_ids)), IoU_users=float(binary_iou(gt, pred, user_ids)),
                BF_road=float(boundary_f1(gt, pred, road_ids)), BF_users=float(boundary_f1(gt, pred, user_ids)))
