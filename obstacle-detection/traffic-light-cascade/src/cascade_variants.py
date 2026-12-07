"""Inference-only variants of the coarse to fine two stage detector (no new training), tuned on the VALIDATION fold only.

Stage 1 proposals are cached once per fold and split.  Variants change how stage 2 is applied:
  scale / min_side : size of the native resolution crop around a proposal
  refine           : second pass of the SAME stage 2 model on crops centred on its own boxes (iterative refinement), fused by weighted box fusion
  flip             : horizontal flip test time augmentation, fused by weighted box fusion
usage: python cascade_variants.py val|test S2_RUN_PREFIX [variant names...]
"""
import os, sys, json, pickle, time
import numpy as np
import cv2
R = r"<PROJECT_ROOT>\Revision_2026"
sys.path.insert(0, R + r"\code")
os.environ.setdefault("WANDB_DISABLED", "true")
from ap_eval import evaluate, iou_mat
from predict_cache import predict_list, load_gts
import cascade as C

DS = os.environ.get('DEFT_DS', 'deft_v2')
C.D = R + '/data/' + DS
D = C.D
CROP = int(os.environ.get('CROP_SIZE', 160))     # stage 2 input side in pixels
C.CROP = CROP
LEDC = [5, 6, 7]
OUT = R + r"\EffDet\results"


def s1_cache(t, split):
    p = f"{OUT}/s1cache_f{t}_{split}.pkl"
    if os.path.exists(p):
        return pickle.load(open(p, 'rb'))
    files = [l.strip() for l in open(f"{D}/splits/fold{t}_{'test' if split == 'test' else 'val'}.txt") if l.strip()]
    out = predict_list(f"{R}/runs/v2_base_f{t}/weights/best.pt", files, 640, conf=0.02, iou=0.6, multi_label=False)
    pickle.dump((files, out), open(p, 'wb'))
    return files, out


def wbf(passes, iou_thr=0.5):
    """passes: list of (cls, conf, xywh) from several passes over the same crop.  Weighted box fusion per class.
    The fused confidence is the sum of member confidences divided by the number of passes (boxes seen by one pass only are down weighted)."""
    n = len(passes)
    cls = np.concatenate([p[0] for p in passes]); cf = np.concatenate([p[1] for p in passes])
    bx = np.concatenate([p[2] for p in passes]) if sum(len(p[0]) for p in passes) else np.zeros((0, 4))
    oc, of, ob = [], [], []
    for c in np.unique(cls):
        idx = np.where(cls == c)[0]
        idx = idx[np.argsort(-cf[idx])]
        used = np.zeros(len(idx), bool)
        for a in range(len(idx)):
            if used[a]:
                continue
            ious = iou_mat(bx[idx[a]:idx[a] + 1], bx[idx])[0]
            mem = np.where((ious >= iou_thr) & ~used)[0]
            used[mem] = True
            w = cf[idx[mem]]
            oc.append(c); of.append(w.sum() / n); ob.append((bx[idx[mem]] * w[:, None]).sum(0) / w.sum())
    if not oc:
        return np.zeros(0, int), np.zeros(0), np.zeros((0, 4))
    return np.array(oc, int), np.array(of), np.array(ob)


def stage2(m2, crops, flip):
    """per crop: (cls 0..2, conf, xywhn in crop)"""
    res = m2.predict(crops, imgsz=CROP, conf=0.01, iou=0.6, verbose=False)
    first = [(r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy(), r.boxes.xywhn.cpu().numpy()) for r in res]
    if not flip:
        return first
    resf = m2.predict([cv2.flip(c, 1) for c in crops], imgsz=CROP, conf=0.01, iou=0.6, verbose=False)
    out = []
    for a, r in zip(first, resf):
        b = r.boxes.xywhn.cpu().numpy().copy()
        if len(b):
            b[:, 0] = 1.0 - b[:, 0]
        out.append(wbf([a, (r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy(), b)]))
    return out


def run(files, s1, m2, cfg, beta=0.5):
    scale, min_side, topk = cfg.get('scale', 1.6), cfg.get('min_side', 64), cfg.get('topk', 40)
    side_for = lambda w, h: max(scale * max(w, h), min_side)
    out = {}
    for p in files:
        img = cv2.imread(p); H, W = img.shape[:2]
        pc, pf, pb = s1[p]
        sel = np.where(np.isin(pc, cfg.get('classes', [5, 6, 7, 9])))[0]
        sel = sel[np.argsort(-pf[sel])][:topk]
        crops, meta = [], []
        for k in sel:
            cx, cy, w, h = pb[k][0] * W, pb[k][1] * H, pb[k][2] * W, pb[k][3] * H
            crop, (x0, y0, s) = C.crop_square(img, cx, cy, side_for(w, h))
            crops.append(crop); meta.append((x0, y0, s, float(pf[k])))
        cl, cn, bl = [], [], []
        if crops:
            for (x0, y0, s, c1), (c, f, b) in zip(meta, stage2(m2, crops, cfg.get('flip', 0))):
                for ci, fi, xy in zip(c, f, b):
                    cl.append(ci + 5); cn.append(float(fi) * (c1 ** beta))
                    bl.append([(x0 + xy[0] * s) / W, (y0 + xy[1] * s) / H, xy[2] * s / W, xy[3] * s / H])
        if cl and cfg.get('refine', 0):
            # iterative refinement: crop around each stage-2 box, run the same model again, fuse with the first estimate
            ca, fa, ba = np.array(cl), np.array(cn), np.array(bl)
            order = np.argsort(-fa)[:cfg.get('refine_top', 20)]
            crops2, meta2 = [], []
            for k in order:
                cx, cy, w, h = ba[k][0] * W, ba[k][1] * H, ba[k][2] * W, ba[k][3] * H
                crop, (x0, y0, s) = C.crop_square(img, cx, cy, side_for(w, h))
                crops2.append(crop); meta2.append((k, x0, y0, s))
            r2 = stage2(m2, crops2, cfg.get('flip', 0))
            for (k, x0, y0, s), (c, f, b) in zip(meta2, r2):
                m = np.where(c + 5 == ca[k])[0]
                if not len(m):
                    continue
                bb = np.array([(x0 + b[m, 0] * s) / W, (y0 + b[m, 1] * s) / H, b[m, 2] * s / W, b[m, 3] * s / H]).T
                io = iou_mat(ba[k:k + 1], bb)[0]
                j = np.argmax(io)
                if io[j] >= 0.3:
                    wgt = cfg.get('refine_w', 0.5)
                    ba[k] = (1 - wgt) * ba[k] + wgt * bb[j]
            bl = ba.tolist()
        if cl:
            ca, fa, ba = np.array(cl), np.array(cn), np.array(bl)
            keep = []
            for c in (5, 6, 7):
                idx = np.where(ca == c)[0]
                if len(idx):
                    keep += [idx[i] for i in C.nms_class(ba[idx], fa[idx], 0.5)]
            keep = np.array(keep, int)
            out[p] = (ca[keep], fa[keep], ba[keep])
        else:
            out[p] = (np.zeros(0, int), np.zeros(0), np.zeros((0, 4)))
    return out


VARIANTS = {
    'ref': {},
    'led_only': {'classes': [5, 6, 7]},          # proposals of the colour classes only
    'housing_only': {'classes': [9]},             # proposals of the housing class only
    'scale1.3': {'scale': 1.3},
    'scale2.0': {'scale': 2.0},
    'scale2.5': {'scale': 2.5},
    'min48': {'min_side': 48},
    'min96': {'min_side': 96},
    'refine': {'refine': 1},
    'flip': {'flip': 1},
    'refine_flip': {'refine': 1, 'flip': 1},
    's2.5_m96': {'scale': 2.5, 'min_side': 96},
    's3.0': {'scale': 3.0},
    'min128': {'min_side': 128},
    's3.0_m128': {'scale': 3.0, 'min_side': 128},
    's2.5_m96_refine': {'scale': 2.5, 'min_side': 96, 'refine': 1},
    's4.0_m160': {'scale': 4.0, 'min_side': 160},
}

if __name__ == '__main__':
    split, prefix = sys.argv[1], sys.argv[2]
    names = sys.argv[3:] or list(VARIANTS)
    from ultralytics import YOLO
    _p = f"{OUT}/variants_{split}_{prefix}.json"
    res = json.load(open(_p)) if os.path.exists(_p) else {}
    for name in names:
        cfg = VARIANTS[name]
        a50, a95, t0 = [], [], time.time()
        pooled_preds, pooled_gt = {}, {}
        for t in range(5):
            files, s1 = s1_cache(t, split)
            m2 = YOLO(f"{R}/runs/{prefix}_f{t}/weights/best.pt")
            pr = run(files, s1, m2, cfg)
            pooled_preds.update(pr); pooled_gt.update(load_gts(files))
        e = evaluate(pooled_preds, pooled_gt, LEDC)
        res[name] = {'LED_AP50': float(np.mean([e[c]['AP50'] for c in LEDC])), 'LED_AP50_95': float(np.mean([e[c]['AP50_95'] for c in LEDC])),
                     'red': e[5]['AP50'], 'green': e[6]['AP50'], 'yellow': e[7]['AP50'], 'sec': time.time() - t0}
        print(split, prefix, name, {k: round(v, 4) for k, v in res[name].items()}, flush=True)
        json.dump(res, open(f"{OUT}/variants_{split}_{prefix}.json", 'w'), indent=1)
