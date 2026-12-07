"""Does detectability depend on the apparent size of the LED at the network input?

For every ground truth LED (578 boxes, out of fold) we record whether a detector finds it (right class, IoU >= 0.5) and its apparent size
a = sqrt(w*h) measured in pixels of the network input (size at 640 input times imgsz/640).  If pixels at the input are what matters, the recall
curves of detectors run at different input sizes should coincide when plotted against a, and not when plotted against the size at 640.
usage: python size_law.py TAG:imgsz[:label] ...        e.g. python size_law.py v2base:640 v2res960:960 v2n1280:1280
Prints recall (any confidence >= 0.001 and conf >= 0.25) per bin of apparent size with Wilson intervals; writes results/size_law.json"""
import os, sys, pickle, json
import numpy as np
import cv2
R = r"<PROJECT_ROOT>\Revision_2026"
sys.path.insert(0, R + r"\code")
from ap_eval import iou_mat
from predict_cache import load_gts
D = R + r"\data\deft_v2"
LED = (5, 6, 7)
files = []
for t in range(5):
    files += [l.strip() for l in open(f"{D}/splits/fold{t}_test.txt") if l.strip()]
gts = load_gts(files)
sizes = {}
for p in files:
    H, W = cv2.imread(p).shape[:2]
    sizes[p] = (H, W)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def outcomes(tag):
    pr = {}
    for t in range(5):
        pr.update(pickle.load(open(f"{R}/results/preds_{tag}_f{t}.pkl", 'rb')))
    rows = []
    for p in files:
        g = gts[p]; g = g[np.isin(g[:, 0], LED)]
        pc, pf, pb = pr[p]
        H, W = sizes[p]
        for row in g:
            s640 = np.sqrt(row[3] * W * row[4] * H) * 640.0 / max(W, H)
            hit = {0.001: False, 0.25: False}
            for thr in hit:
                k = (pc == row[0]) & (pf >= thr)
                if k.any() and (iou_mat(row[None, 1:], pb[k])[0] >= 0.5).any():
                    hit[thr] = True
            rows.append((s640, hit[0.001], hit[0.25]))
    return np.array(rows, float)


if __name__ == '__main__':
    specs = [a.split(':') for a in sys.argv[1:]]
    edges = [0, 5, 7, 9, 11, 13, 16, 20, 1e9]
    out = {}
    for sp in specs:
        tag, imgsz = sp[0], float(sp[1])
        lab = sp[2] if len(sp) > 2 else tag
        r = outcomes(tag)
        a = r[:, 0] * imgsz / 640.0
        out[lab] = {}
        print(f'== {lab} (input {int(imgsz)}), n={len(r)}  columns: apparent size bin | n | recall any conf | recall conf>=0.25')
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (a >= lo) & (a < hi)
            n = int(m.sum())
            if n == 0:
                continue
            k1, k2 = int(r[m, 1].sum()), int(r[m, 2].sum())
            l1, h1 = wilson(k1, n); l2, h2 = wilson(k2, n)
            print(f'  {lo:>4.0f}-{(hi if hi < 1e8 else 999):>3.0f} px  n={n:3d}  any {k1 / n:5.1%} [{l1:.2f},{h1:.2f}]  conf>=0.25 {k2 / n:5.1%} [{l2:.2f},{h2:.2f}]')
            out[lab][f'{lo:.0f}-{hi:.0f}'] = {'n': n, 'recall_any': k1 / n, 'recall_025': k2 / n}
    json.dump(out, open(R + r"\EffDet\results\size_law.json", 'w'), indent=1)
