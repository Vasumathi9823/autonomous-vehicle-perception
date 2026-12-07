"""Montage of missed or badly localised LEDs of one fold for the cascade system, to see what the failures look like.
usage: python fold_failures.py FOLD [class 5|6|7] [n]    -> EffDet/figures/fold<k>_failures_c<class>.png"""
import os, sys, pickle
import numpy as np
import cv2
R = r"<PROJECT_ROOT>\Revision_2026"
sys.path.insert(0, R + r"\code")
from ap_eval import iou_mat
from predict_cache import load_gts

t = int(sys.argv[1]); cls = int(sys.argv[2]) if len(sys.argv) > 2 else 5; n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
D = R + r"\data\deft_v2"
files = [l.strip() for l in open(f"{D}/splits/fold{t}_test.txt") if l.strip()]
gts = load_gts(files)
pr = pickle.load(open(f"{R}/results/preds_v2cascade_f{t}.pkl", 'rb'))
tiles = []
for p in files:
    g = gts[p]; g = g[g[:, 0] == cls]
    if not len(g):
        continue
    pc, pf, pb = pr[p]
    k = (pc == cls) & (pf >= 0.1)
    img = cv2.imread(p); H, W = img.shape[:2]
    for row in g:
        ious = iou_mat(row[None, 1:], pb[k])[0] if k.any() else np.zeros(0)
        ok = len(ious) and ious.max() >= 0.5
        if ok:
            continue
        cx, cy, bw, bh = row[1] * W, row[2] * H, row[3] * W, row[4] * H
        s = max(5 * max(bw, bh), 80)
        x0, y0 = int(cx - s / 2), int(cy - s / 2)
        crop = np.full((int(s), int(s), 3), 114, np.uint8)
        sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + int(s), W), min(y0 + int(s), H)
        crop[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
        crop = cv2.resize(crop, (240, 240), interpolation=cv2.INTER_CUBIC)
        f = 240 / s
        cv2.rectangle(crop, (int((cx - bw / 2 - x0) * f), int((cy - bh / 2 - y0) * f)), (int((cx + bw / 2 - x0) * f), int((cy + bh / 2 - y0) * f)), (0, 255, 0), 1)
        for j in np.where(k)[0]:
            bx = pb[j] * np.array([W, H, W, H])
            cv2.rectangle(crop, (int((bx[0] - bx[2] / 2 - x0) * f), int((bx[1] - bx[3] / 2 - y0) * f)), (int((bx[0] + bx[2] / 2 - x0) * f), int((bx[1] + bx[3] / 2 - y0) * f)), (0, 0, 255), 1)
        cv2.putText(crop, os.path.basename(p)[:22], (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        tiles.append(crop)
print('missed', len(tiles), 'LEDs of class', cls, 'in fold', t)
tiles = tiles[:n]
cols = 4
while len(tiles) % cols:
    tiles.append(np.zeros((240, 240, 3), np.uint8))
rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
out = R + rf"\EffDet\figures\fold{t}_failures_c{cls}.png"
cv2.imwrite(out, np.vstack(rows)); print(out)
