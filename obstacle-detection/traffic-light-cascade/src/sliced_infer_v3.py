"""Sliced inference as in SAHI (Akyon et al., arXiv 2202.06934), applied to the plain YOLO11n baseline of one fold, as a literature benchmark.

The frame is cut into overlapping square tiles, each tile is resized to the 640 pixel network input, the detections of all tiles
and of the full frame are mapped back and merged with class wise NMS.  No fine tuning on slices is used (inference only).
The tile side is given relative to the longer image side so that both image resolutions of DEFT (1920x1080 and 640x640) are treated alike:
  rel = 0.5 -> about 2x2 tiles (2x zoom),  rel = 0.33 -> about 3x3 tiles (3x zoom), overlap 0.2.
usage: python sliced_infer.py FOLD [rel ...]   -> results/preds_v3sliced<rel*100>_f<FOLD>.pkl  (test frames)"""
import os, sys, pickle, time
import numpy as np
import cv2
R = r"<PROJECT_ROOT>\Revision_2026"
sys.path.insert(0, R + r"\code")
from predict_cache import predict_arrays, load_gts
from ap_eval import evaluate, iou_mat

t = int(sys.argv[1])
rels = [float(a) for a in sys.argv[2:]] or [0.5, 0.33]
D = R + r"\data\deft_v3"
files = [l.strip() for l in open(f"{D}/splits/fold{t}_test.txt") if l.strip()]
SUF = os.environ.get('BASE_SUFFIX', '')          # '_e150' selects the 150 epoch baseline
w = f"{R}/runs/v3_base_f{t}{SUF}/weights/best.pt"
gts = load_gts(files)


def tiles(H, W, side, overlap=0.2):
    step = max(int(side * (1 - overlap)), 1)
    xs = list(range(0, max(W - side, 0) + 1, step)); ys = list(range(0, max(H - side, 0) + 1, step))
    if xs[-1] + side < W: xs.append(max(W - side, 0))
    if ys[-1] + side < H: ys.append(max(H - side, 0))
    return [(x, y, min(side, W - x), min(side, H - y)) for y in ys for x in xs]


def nms_cls(c, f, b, thr=0.5):
    keep = []
    for k in np.unique(c):
        idx = np.where(c == k)[0]; idx = idx[np.argsort(-f[idx])]
        while len(idx):
            keep.append(idx[0])
            if len(idx) == 1:
                break
            idx = idx[1:][iou_mat(b[idx[0]:idx[0] + 1], b[idx[1:]])[0] < thr]
    keep = np.array(keep, int)
    return c[keep], f[keep], b[keep]


for rel in rels:
    out, n_tiles, t0 = {}, [], time.time()
    for p in files:
        img = cv2.imread(p); H, W = img.shape[:2]
        side = int(round(rel * max(H, W)))
        tl = tiles(H, W, side)
        n_tiles.append(len(tl))
        ims = [img] + [img[y:y + h, x:x + ww] for (x, y, ww, h) in tl]
        res = predict_arrays(w, ims, 640, conf=0.001, iou=0.6)
        C, Fc, B = [res[0][0]], [res[0][1]], [res[0][2]]
        for (x, y, ww, h), (c, f, b) in zip(tl, res[1:]):
            if len(c):
                C.append(c); Fc.append(f)
                B.append(np.stack([(x + b[:, 0] * ww) / W, (y + b[:, 1] * h) / H, b[:, 2] * ww / W, b[:, 3] * h / H], 1))
        c, f, b = np.concatenate(C), np.concatenate(Fc), np.concatenate(B)
        out[p] = nms_cls(c, f, b) if len(c) else (c, f, b)
    tag = f"v3sliced{int(round(rel * 100))}{SUF}"
    pickle.dump(out, open(f"{R}/results/preds_{tag}_f{t}.pkl", 'wb'))
    e = evaluate(out, gts, [5, 6, 7])
    print(tag, 'fold', t, 'mean tiles %.1f' % np.mean(n_tiles), 'LED AP50 %.3f' % np.mean([e[c]['AP50'] for c in (5, 6, 7)]), '%.0fs' % (time.time() - t0), flush=True)
