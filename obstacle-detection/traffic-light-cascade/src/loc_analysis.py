"""For every ground truth LED that is found with the right class but IoU < 0.5, show how the box differs (signed pixel offsets, size ratio).
usage: python loc_analysis.py SYS_TAG"""
import sys, pickle, collections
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
rows = []
allious = []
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
        if not len(pb): continue
        m = pc == c
        if not m.any(): continue
        ious = iou_mat(b[None], pb[m])[0]
        j = np.argmax(ious)
        bb = pb[m][j]
        allious.append(ious[j])
        if ious[j] < 0.5 and ious[j] >= 0.1:
            rows.append((c, ious[j], (bb[0]-b[0])*W*s, (bb[1]-b[1])*H*s, bb[2]*W*s, b[2]*W*s, bb[3]*H*s, b[3]*H*s, img))
allious = np.array(allious)
print('image size example', cv2.imread(files[0]).shape)
print('best IoU of right class detection, all found GT:', len(allious), 'quantiles 5,10,25,50,75,90:', np.round(np.quantile(allious, [.05,.1,.25,.5,.75,.9]), 3))
r = np.array([x[1:8] for x in rows])
print('loc cases', len(rows))
print('IoU mean %.3f' % r[:,0].mean())
print('dx  px (pred-gt): mean %.2f  mean abs %.2f' % (r[:,1].mean(), np.abs(r[:,1]).mean()))
print('dy  px (pred-gt): mean %.2f  mean abs %.2f' % (r[:,2].mean(), np.abs(r[:,2]).mean()))
print('width  pred %.2f gt %.2f ratio %.2f' % (r[:,3].mean(), r[:,4].mean(), (r[:,3]/r[:,4]).mean()))
print('height pred %.2f gt %.2f ratio %.2f' % (r[:,5].mean(), r[:,6].mean(), (r[:,5]/r[:,6]).mean()))
print('GT width median %.2f px, GT height median %.2f px (640 scale)' % (np.median(r[:,4]), np.median(r[:,6])))
# how many loc cases are one-pixel scale errors: IoU of the GT box with itself shifted by 1 px
for c in LED:
    q = [x for x in rows if x[0] == c]
    print({5:'red',6:'green',7:'yellow'}[c], len(q), 'mean IoU %.3f' % np.mean([x[1] for x in q]), 'w ratio %.2f h ratio %.2f' % (np.mean([x[5]/x[6] for x in q]), np.mean([x[7]/x[8] if False else x[5]/x[6] for x in q])))
