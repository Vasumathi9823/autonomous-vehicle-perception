"""Shared helpers for the analyses that answer the review of the paper draft (BSTLD official test video).

Predictions everywhere are dicts  file -> (class ids, confidences, boxes xywh normalized to the frame), classes 0 red, 1 green, 2 yellow, 3 off.
"""
import os, sys, glob, pickle
import numpy as np
import cv2
R = "<PROJECT_ROOT>/Revision_2026"
sys.path.insert(0, R + "/code")
sys.path.insert(0, R + "/EffDet/code")
os.environ.setdefault("WANDB_DISABLED", "true")
import cascade as C
from predict_cache import load_gts
from ap_eval import iou_mat, compute_ap
C.CROP = 160
OUT = R + "/EffDet/results/review"
os.makedirs(OUT, exist_ok=True)
BINS = [3, 4, 5, 6, 8, 11, 16, 24, 60]          # lamp diameter in native pixels (shorter box side), as in the paper figure
EMPTY = (np.zeros(0, int), np.zeros(0), np.zeros((0, 4)))


def test_files(step=1):
    fs = sorted((q.replace(chr(92), "/") for q in glob.glob(f"{R}/data/bstld/test/images/*.png")), key=lambda f: int(os.path.basename(f)[:-4]))
    return fs[::step]


def side_for(w, h, scale=1.6, min_side=64):
    return max(scale * max(w, h), min_side)


def nms_merge(cl, cf, bx):
    """class wise NMS at IoU 0.5 over lists of arrays."""
    if not cl or not sum(len(x) for x in cl):
        return EMPTY
    ca, fa, ba = np.concatenate(cl), np.concatenate(cf), np.concatenate(bx)
    keep = []
    for c in range(4):
        idx = np.where(ca == c)[0]
        if len(idx):
            keep += [idx[j] for j in C.nms_class(ba[idx], fa[idx], 0.5)]
    keep = np.array(keep, int)
    return ca[keep], fa[keep], ba[keep]


def stage2_on_crops(m2, crops, meta, W, H, beta=0.5):
    """meta: (x0, y0, s, s1score, scale_back) where crop pixel coordinates map to frame pixels by x0 + u * s / scale_back."""
    cl, cf, bx = [], [], []
    if not crops:
        return cl, cf, bx
    for (x0, y0, s, c1, k), r in zip(meta, m2.predict(crops, imgsz=160, conf=0.01, iou=0.6, verbose=False)):
        b = r.boxes
        xy = b.xywhn.cpu().numpy()
        if len(xy):
            cl.append(b.cls.cpu().numpy().astype(int))
            cf.append(b.conf.cpu().numpy() * c1 ** beta)
            bx.append(np.stack([(x0 + xy[:, 0] * s) / k / W, (y0 + xy[:, 1] * s) / k / H, xy[:, 2] * s / k / W, xy[:, 3] * s / k / H], 1))
    return cl, cf, bx


def read_flags(preds, gts, conf=0.25, iou=0.5):
    """per annotated light with a state: (lamp diameter px, head length px, read flag). A light is read when a detection of its class
    with confidence >= conf and IoU >= iou exists."""
    rows = []
    for p, g in gts.items():
        if not len(g):
            continue
        pc, pf, pb = preds.get(p, EMPTY)
        for x in g:
            c = int(x[0])
            if c == 3:
                continue
            lamp, head = min(x[3] * 1280, x[4] * 720), max(x[3] * 1280, x[4] * 720)
            sel = np.where((pc == c) & (pf >= conf))[0]
            ok = bool(len(sel) and iou_mat(x[None, 1:], pb[sel]).max() >= iou)
            rows.append((lamp, head, ok))
    return np.array(rows, float)


def binned(rows, col=0, edges=BINS):
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (rows[:, col] >= a) & (rows[:, col] < b)
        out.append({'bin': f"{a}-{b}", 'n': int(m.sum()), 'read': float(rows[m, 2].mean()) if m.sum() else None})
    return out


def frame_records(preds, gts, classes=(0, 1, 2), thr=0.5):
    """per frame and class: (confidences, true positive flags, number of annotated lights), with the matching of ap_eval.ap_class.
    Lets the AP be recomputed quickly for resampled sets of frames."""
    rec = {}
    for img, g0 in gts.items():
        pc, pf, pb = preds.get(img, EMPTY)
        r = {}
        for cls in classes:
            g = g0[g0[:, 0] == cls] if len(g0) else g0
            sel = np.where(pc == cls)[0]
            sel = sel[np.argsort(-pf[sel], kind='stable')]
            tp = np.zeros(len(sel), bool)
            if len(g) and len(sel):
                M = iou_mat(g[:, 1:], pb[sel])
                gi, pj = np.where(M >= thr)
                if len(gi):
                    order = np.argsort(-M[gi, pj], kind='stable')
                    gi, pj = gi[order], pj[order]
                    _, u = np.unique(pj, return_index=True); gi, pj = gi[u], pj[u]
                    _, u = np.unique(gi, return_index=True); gi, pj = gi[u], pj[u]
                    tp[pj] = True
            r[cls] = (pf[sel].astype(float), tp, len(g))
        rec[img] = r
    return rec


def map_from_records(rec, frames, classes=(0, 1, 2)):
    aps = []
    for cls in classes:
        f = np.concatenate([rec[k][cls][0] for k in frames]); t = np.concatenate([rec[k][cls][1] for k in frames])
        n = sum(rec[k][cls][2] for k in frames)
        if n == 0:
            aps.append(np.nan); continue
        if not len(f):
            aps.append(0.0); continue
        o = np.argsort(-f, kind='stable'); t = t[o].astype(float)
        tpc, fpc = np.cumsum(t), np.cumsum(1 - t)
        ap, _, _ = compute_ap(tpc / n, tpc / (tpc + fpc))
        aps.append(ap)
    return float(np.nanmean(aps)), aps


def save(obj, name):
    pickle.dump(obj, open(f"{OUT}/{name}.pkl", 'wb'))


def load(name):
    return pickle.load(open(f"{OUT}/{name}.pkl", 'rb'))
