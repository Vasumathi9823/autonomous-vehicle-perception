"""Box bias and spread of the cascade against the audited ground truth, plus a label noise simulation.
usage: python loc_analysis2.py SYS_TAG"""
import sys, pickle
import numpy as np, cv2
R = r"<PROJECT_ROOT>\Revision_2026"
sys.path.insert(0, R + r"\code")
from ap_eval import iou_mat
from predict_cache import load_gts
from pooled_eval import D, LED
tag = sys.argv[1]
files = []
for t in range(5):
    files += [l.strip() for l in open(f"{D}/splits/fold{t}_test.txt") if l.strip()]
g3 = load_gts([f.replace('data/deft_v2', 'data/deft_v3') for f in files])
gts = {f: g3[f.replace('data/deft_v2', 'data/deft_v3')] for f in files}
preds = {}
for t in range(5):
    preds.update({k.replace('data/deft_v3', 'data/deft_v2'): v for k, v in pickle.load(open(f"{R}/results/preds_{tag}_f{t}.pkl", 'rb')).items()})
rec = []
for img in files:
    g = gts[img]; g = g[np.isin(g[:, 0], LED)]
    if not len(g): continue
    pc, pf, pb = preds[img]
    k = np.isin(pc, LED) & (pf >= 0.05)
    pc, pf, pb = pc[k], pf[k], pb[k]
    H, W = cv2.imread(img).shape[:2]
    s = 640.0 / max(W, H)
    for gi in range(len(g)):
        c, b = int(g[gi, 0]), g[gi, 1:]
        m = pc == c
        if not len(pb) or not m.any(): continue
        ious = iou_mat(b[None], pb[m])[0]
        j = np.argmax(ious)
        if ious[j] < 0.1: continue
        bb = pb[m][j]
        rec.append((c, ious[j], (bb[0]-b[0])*W*s, (bb[1]-b[1])*H*s, np.log(bb[2]/b[2]), np.log(bb[3]/b[3]), b[2]*W*s, b[3]*H*s))
r = np.array(rec)
print('found with right class (IoU>=0.1):', len(r))
for c, n in ((5, 'red'), (6, 'green'), (7, 'yellow')):
    q = r[r[:, 0] == c]
    print(f'{n:7s} n={len(q):3d} IoU median {np.median(q[:,1]):.3f} | dx mean {q[:,2].mean():+.2f} sd {q[:,2].std():.2f} px | dy mean {q[:,3].mean():+.2f} sd {q[:,3].std():.2f} px | width ratio median {np.exp(np.median(q[:,4])):.3f} (sd log {q[:,4].std():.3f}) | height ratio median {np.exp(np.median(q[:,5])):.3f} (sd log {q[:,5].std():.3f}) | GT w {np.median(q[:,6]):.1f} h {np.median(q[:,7]):.1f}')
# noise simulation: GT box jittered with centre sd s_c px and log size sd s_s
rng = np.random.default_rng(0)
gw, gh = 7.0, 9.0
print('simulation for a 7x9 px box: fraction with IoU>=0.5 and median IoU for centre sd (px) / log size sd')
for sc in (0.5, 0.75, 1.0, 1.5):
    for ss in (0.05, 0.1, 0.15, 0.2):
        n = 20000
        cx, cy = rng.normal(0, sc, n), rng.normal(0, sc, n)
        w = gw * np.exp(rng.normal(0, ss, n)); h = gh * np.exp(rng.normal(0, ss, n))
        ix = np.clip(np.minimum(gw/2, cx + w/2) - np.maximum(-gw/2, cx - w/2), 0, None)
        iy = np.clip(np.minimum(gh/2, cy + h/2) - np.maximum(-gh/2, cy - h/2), 0, None)
        inter = ix * iy
        iou = inter / (gw*gh + w*h - inter)
        print(f'  centre sd {sc:.2f}  size sd {ss:.2f}: IoU>=0.5 {np.mean(iou>=0.5):.3f}  median {np.median(iou):.3f}  q10 {np.quantile(iou,0.1):.3f}')
