"""AP at IoU 0.5 inside object size bins (COCO style ignore rules), so that a result can be compared with published size specific numbers.

Bins follow the relative area of the box (box area divided by image area), as used for BSTLD in the traffic light proposal paper (Sanitz et al., 2023):
  tiny a <= 0.01 percent, small 0.01 < a <= 0.03 percent, medium 0.03 < a <= 0.05 percent, large a > 0.05 percent.
Rules inside one bin: ground truth outside the bin is ignored, a detection that matches an ignored ground truth (IoU >= 0.5) is ignored,
a detection that matches nothing and whose own area lies outside the bin is ignored, every other unmatched detection is a false alarm.
The exact protocol of the published numbers is not stated in the paper, so a comparison is indicative.
usage (library):  from size_bins import score_bins ; score_bins(preds, files)
"""
import sys
import numpy as np
R = "<PROJECT_ROOT>/Revision_2026"
sys.path.insert(0, R + "/code")
from ap_eval import iou_mat
from predict_cache import load_gts
from ultralytics.utils.metrics import compute_ap

BINS = {'tiny': (0.0, 1e-4), 'small': (1e-4, 3e-4), 'medium': (3e-4, 5e-4), 'large': (5e-4, 1.0)}


def ap_bin(preds, gts, cls, lo, hi, thr=0.5):
    n_pos = 0
    recs = []
    for img, g in gts.items():
        g = g[g[:, 0] == cls] if len(g) else g
        area = g[:, 3] * g[:, 4] if len(g) else np.zeros(0)
        inb = (area > lo) & (area <= hi)
        n_pos += int(inb.sum())
        pc, pf, pb = preds.get(img, (np.zeros(0, int), np.zeros(0), np.zeros((0, 4))))
        sel = np.where(pc == cls)[0]
        if len(sel) == 0:
            continue
        sel = sel[np.argsort(-pf[sel], kind='stable')]
        pa = pb[sel, 2] * pb[sel, 3]
        M = iou_mat(g[:, 1:], pb[sel]) if len(g) else np.zeros((0, len(sel)))
        used = np.zeros(len(g), bool)
        for j in range(len(sel)):
            cand = np.where((M[:, j] >= thr) & inb & ~used)[0] if len(g) else []
            if len(cand):
                k = cand[np.argmax(M[cand, j])]
                used[k] = True
                recs.append((pf[sel[j]], 1))
                continue
            ign = len(g) and bool(((M[:, j] >= thr) & ~inb).any())
            if ign or not (lo < pa[j] <= hi):
                continue
            recs.append((pf[sel[j]], 0))
    if n_pos == 0:
        return np.nan, 0
    if not recs:
        return 0.0, n_pos
    recs.sort(key=lambda x: -x[0])
    tp = np.array([r[1] for r in recs])
    tpc, fpc = np.cumsum(tp), np.cumsum(1 - tp)
    ap, _, _ = compute_ap(tpc / n_pos, tpc / (tpc + fpc))
    return float(ap), n_pos


def score_bins(preds, files, classes=(0, 1, 2)):
    gts = load_gts(files)
    out = {}
    for name, (lo, hi) in BINS.items():
        aps = [ap_bin(preds, gts, c, lo, hi) for c in classes]
        out[name] = {'mAP50': float(np.nanmean([a for a, n in aps])) if any(n for a, n in aps) else float('nan'), 'n_gt': int(sum(n for a, n in aps)),
                     'per_class': [a for a, n in aps]}
    return out
