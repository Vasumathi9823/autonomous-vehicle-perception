"""Stand-alone COCO-style detection evaluation (AP at IoU thresholds) so that arbitrary pipelines (cascades) can be
scored with exactly the same code as plain detectors."""
import numpy as np
from ultralytics.utils.metrics import compute_ap


def xyxy(b):
    return np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)


def iou_mat(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    A, B = xyxy(a), xyxy(b)
    iw = np.clip(np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None)
    inter = iw * ih
    aa = (a[:, 2] * a[:, 3])[:, None]; bb = (b[:, 2] * b[:, 3])[None, :]
    return inter / (aa + bb - inter + 1e-12)


def ap_class(preds, gts, cls, thr):
    """Ultralytics-style matching (IoU-sorted, one-to-one) then global confidence-sorted AP."""
    n_gt = 0
    recs = []   # (conf, tp)
    for img, g in gts.items():
        g = g[g[:, 0] == cls] if len(g) else g
        n_gt += len(g)
        pc, pf, pb = preds.get(img, (np.zeros(0, int), np.zeros(0), np.zeros((0, 4))))
        sel = np.where(pc == cls)[0]
        if len(sel) == 0:
            continue
        sel = sel[np.argsort(-pf[sel], kind='stable')]   # predictions in descending confidence (as the validator's NMS output)
        tp = np.zeros(len(sel), bool)
        if len(g):
            M = iou_mat(g[:, 1:], pb[sel])           # [n_gt, n_pred]
            gi, pj = np.where(M >= thr)
            if len(gi):
                # identical to ultralytics engine/validator.py match_predictions (v8.4): best-IoU GT per prediction, then
                # for every GT the first prediction in confidence order (np.unique returns indices ordered by prediction)
                order = np.argsort(-M[gi, pj], kind='stable')
                gi, pj = gi[order], pj[order]
                _, u = np.unique(pj, return_index=True); gi, pj = gi[u], pj[u]
                _, u = np.unique(gi, return_index=True); gi, pj = gi[u], pj[u]
                tp[pj] = True
        for k, f in enumerate(pf[sel]):
            recs.append((f, int(tp[k])))   # sel is already confidence-sorted
    if n_gt == 0:
        return np.nan
    if not recs:
        return 0.0
    recs.sort(key=lambda x: -x[0])
    tp = np.array([r[1] for r in recs]); fp = 1 - tp
    tpc, fpc = np.cumsum(tp), np.cumsum(fp)
    rec = tpc / n_gt
    prec = tpc / (tpc + fpc)
    ap, _, _ = compute_ap(rec, prec)
    return float(ap)


def evaluate(preds, gts, classes):
    out = {}
    for c in classes:
        out[c] = {'AP50': ap_class(preds, gts, c, 0.5),
                  'AP50_95': float(np.nanmean([ap_class(preds, gts, c, t) for t in np.arange(0.5, 0.96, 0.05)]))}
    return out
