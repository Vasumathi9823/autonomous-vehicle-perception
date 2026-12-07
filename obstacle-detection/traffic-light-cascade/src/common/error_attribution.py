"""Where is the LED accuracy lost?  For every ground-truth LED of the 1,516 out-of-fold frames, classify the outcome of a system.

Outcomes (using the final detections of the system, any confidence >= conf_min, best-IoU rule):
  correct      a detection of the right class with IoU >= 0.5
  colour       IoU >= 0.5 with a detection of a wrong LED class and none of the right class
  loc          best IoU of any LED detection is in [0.1, 0.5)  (found, but the box is poor)
  miss         no LED detection with IoU >= 0.1
Also reports stage-1 proposal recall (any class of {red,green,yellow,tlight}, IoU >= 0.3) for the cascade, by object size.
usage: python error_attribution.py [system] [conf_min]
"""
import os, sys, pickle, collections, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ap_eval import iou_mat
from predict_cache import load_gts
from pooled_eval import load_system, R, D, LED

system = sys.argv[1] if len(sys.argv) > 1 else 'cascade'
conf_min = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05
files = []
for t in range(5):
    files += [l.strip() for l in open(f"{D}/splits/fold{t}_test.txt") if l.strip()]
gts = load_gts(files)
preds = load_system(system, files)
s1 = load_system('base', files)
import cv2
rows = []
for img in files:
    g = gts[img]
    g = g[np.isin(g[:, 0], LED)]
    if not len(g):
        continue
    H, W = cv2.imread(img).shape[:2]
    pc, pf, pb = preds[img]
    k = np.isin(pc, LED) & (pf >= conf_min)
    pc_, pb_ = pc[k], pb[k]
    c1, f1, b1 = s1[img]
    k1 = np.isin(c1, [5, 6, 7, 9]) & (f1 >= 0.02)
    b1_ = b1[k1]
    for gi in range(len(g)):
        cls, box = int(g[gi, 0]), g[gi, 1:]
        size640 = np.sqrt(box[2] * W * box[3] * H) * 640.0 / max(W, H)
        out = 'miss'
        if len(pb_):
            ious = iou_mat(box[None], pb_)[0]
            ok = (ious >= 0.5) & (pc_ == cls)
            if ok.any():
                out = 'correct'
            elif ((ious >= 0.5) & (pc_ != cls)).any():
                out = 'colour'
            elif (ious >= 0.1).any():
                out = 'loc'
        prop = bool(len(b1_) and (iou_mat(box[None], b1_)[0] >= 0.3).any())
        rows.append((cls, size640, out, prop))
names = {5: 'red', 6: 'green', 7: 'yellow'}
print(f'system={system} conf_min={conf_min} LED boxes={len(rows)}')
bins = [(0, 7), (7, 12), (12, 20), (20, 1e9)]
for title, sel in [('all', lambda r: True)] + [(names[c], (lambda r, c=c: r[0] == c)) for c in LED] + \
        [(f'size {a}-{b if b < 1e8 else "inf"}', (lambda r, a=a, b=b: a <= r[1] < b)) for a, b in bins]:
    rr = [r for r in rows if sel(r)]
    if not rr:
        continue
    cnt = collections.Counter(r[2] for r in rr)
    n = len(rr)
    prop = np.mean([r[3] for r in rr])
    print(f'{title:12s} n={n:4d}  correct {cnt["correct"]/n:5.1%}  colour {cnt["colour"]/n:5.1%}  loc {cnt["loc"]/n:5.1%}  miss {cnt["miss"]/n:5.1%}  | stage1 proposal recall {prop:5.1%}')
# false positives: high-confidence LED detections that match no GT LED (IoU>=0.5 same class)
fp = collections.Counter(); tot = collections.Counter()
for img in files:
    g = gts[img]
    pc, pf, pb = preds[img]
    for c in LED:
        sel = np.where((pc == c) & (pf >= 0.5))[0]
        gg = g[g[:, 0] == c]
        for j in sel:
            tot[c] += 1
            if not (len(gg) and (iou_mat(pb[j:j + 1], gg[:, 1:])[0] >= 0.5).any()):
                fp[c] += 1
print('false positives among detections with conf>=0.5:', {names[c]: f'{fp[c]}/{tot[c]}' for c in LED})
