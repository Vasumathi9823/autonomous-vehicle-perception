"""Are the box errors label noise or model variance?  Compare two independently trained cascades with each other and with the ground truth.
usage: python model_agreement.py TAG_A TAG_B"""
import sys, pickle
import numpy as np, cv2
R = r"<PROJECT_ROOT>\Revision_2026"
sys.path.insert(0, R + r"\code")
from ap_eval import iou_mat
from predict_cache import load_gts
from pooled_eval import D, LED
A, B = sys.argv[1], sys.argv[2]
files = []
for t in range(5):
    files += [l.strip() for l in open(f"{D}/splits/fold{t}_test.txt") if l.strip()]
g3 = load_gts([f.replace('data/deft_v2', 'data/deft_v3') for f in files])
gts = {f: g3[f.replace('data/deft_v2', 'data/deft_v3')] for f in files}
def load(tag):
    p = {}
    for t in range(5):
        p.update({k.replace('data/deft_v3', 'data/deft_v2'): v for k, v in pickle.load(open(f"{R}/results/preds_{tag}_f{t}.pkl", 'rb')).items()})
    return p
pa, pb_ = load(A), load(B)
iga, igb, iab, n = [], [], [], 0
sa, sb = [], []
for img in files:
    g = gts[img]; g = g[np.isin(g[:, 0], LED)]
    if not len(g): continue
    ca, fa, ba = pa[img]; cb, fb, bb = pb_[img]
    ka = np.isin(ca, LED) & (fa >= 0.05); kb = np.isin(cb, LED) & (fb >= 0.05)
    ca, ba = ca[ka], ba[ka]; cb, bb = cb[kb], bb[kb]
    for gi in range(len(g)):
        c, b = int(g[gi, 0]), g[gi, 1:]
        ma, mb = ca == c, cb == c
        if not ma.any() or not mb.any(): continue
        ia = iou_mat(b[None], ba[ma])[0]; ib = iou_mat(b[None], bb[mb])[0]
        ja, jb = np.argmax(ia), np.argmax(ib)
        if ia[ja] < 0.3 or ib[jb] < 0.3: continue
        boxa, boxb = ba[ma][ja], bb[mb][jb]
        iga.append(ia[ja]); igb.append(ib[jb]); iab.append(iou_mat(boxa[None], boxb[None])[0, 0])
iga, igb, iab = map(np.array, (iga, igb, iab))
print('GT LEDs found by both models (IoU>=0.3):', len(iab))
q = [.1, .25, .5, .75, .9]
print('IoU model A vs GT   quantiles', np.round(np.quantile(iga, q), 3), ' share >=0.5: %.3f' % (iga >= 0.5).mean())
print('IoU model B vs GT   quantiles', np.round(np.quantile(igb, q), 3), ' share >=0.5: %.3f' % (igb >= 0.5).mean())
print('IoU model A vs B    quantiles', np.round(np.quantile(iab, q), 3), ' share >=0.5: %.3f' % (iab >= 0.5).mean())
print('mean of A and B boxes would be closer to GT? (see fused script)')
