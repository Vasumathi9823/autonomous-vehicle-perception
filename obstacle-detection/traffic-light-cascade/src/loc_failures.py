"""Montage of missed or badly localised LEDs of one fold for the cascade system, to see what the failures look like.
usage: python fold_failures.py FOLD [class 5|6|7] [n]    -> EffDet/figures/fold<k>_failures_c<class>.png"""
import os, sys, pickle
import numpy as np
import cv2
R = r"<PROJECT_ROOT>\Revision_2026"
sys.path.insert(0, R + r"\code")
from ap_eval import iou_mat
from predict_cache import load_gts

t = -1; n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
D = R + r"\data\deft_v2"
files, pr = [], {}
for k in range(5):
    fl = [l.strip() for l in open(f"{D}/splits/fold{k}_test.txt") if l.strip()]
    files += fl; pr.update(pickle.load(open(f"{R}/results/preds_v2cascade_f{k}.pkl", 'rb')))
gts = load_gts(files)
tiles = []
cand = []
for p in files:
    g = gts[p]; g = g[np.isin(g[:, 0], (5, 6, 7))]
    if not len(g):
        continue
    pc, pf, pb = pr[p]
    k = np.isin(pc, (5, 6, 7)) & (pf >= 0.05)
    img = cv2.imread(p); H, W = img.shape[:2]
    for row in g:
        ious = iou_mat(row[None, 1:], pb[k])[0] if k.any() else np.zeros(0)
        ok = (not len(ious)) or ious.max() < 0.1 or ious.max() >= 0.5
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
        cand.append({'n': len(tiles) + 1, 'image': p, 'cls': int(row[0]), 'box': [float(v) for v in row[1:]]})
        cv2.putText(crop, '#%d ' % (len(tiles) + 1) + {5: 'RED', 6: 'GREEN', 7: 'YELLOW'}[int(row[0])], (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        tiles.append(crop)
print('LED boxes with no LED detection (IoU>=0.1, conf>=0.05):', len(tiles))
tiles = tiles[:n]
cols = 6
while len(tiles) % cols:
    tiles.append(np.zeros((240, 240, 3), np.uint8))
rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
out = R + r"\EffDet\figures\loc_failures.png"
cv2.imwrite(out, np.vstack(rows)); print(out)
import json
json.dump(cand, open(R + "/EffDet/results/loc_candidates.json", "w"), indent=1)
for c in cand:
    print(c["n"], os.path.basename(c["image"])[:60], c["cls"])
