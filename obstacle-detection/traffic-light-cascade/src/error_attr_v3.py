"""Where is the LED accuracy lost, on the audited labels (DEFT-v3) and the retrained systems?

For a system (cached out-of-fold predictions results/preds_<TAG>_f{0..4}.pkl) and the stage 1 detector it refines:
 1. every ground truth LED is assigned an outcome from the detections with score >= conf_min:
      correct  right class, IoU >= 0.5
      colour   IoU >= 0.5 but only with a wrong LED class
      loc      best IoU of an LED detection lies in [0.1, 0.5)   (found, box poor)
      miss     no LED detection with IoU >= 0.1
    and whether stage 1 proposed it (any class red/green/yellow/housing with score >= 0.02, IoU >= 0.3)
 2. maximum recall at IoU 0.5 over all scores (the ceiling of the average precision) for each class
 3. false alarms with score >= 0.3 split into: duplicate of a matched box, wrong colour on a real LED, poor box on a real LED, pure background.
usage: python error_attr_v3.py SYS_TAG S1_TAG [conf_min]
"""
import os, sys, pickle, collections
import numpy as np
import cv2
R = r"<PROJECT_ROOT>\Revision_2026"
sys.path.insert(0, R + r"\code")
from ap_eval import iou_mat
from predict_cache import load_gts
from pooled_eval import D, LED

tag, s1tag = sys.argv[1], sys.argv[2]
conf_min = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05
files = []
for t in range(5):
    files += [l.strip() for l in open(f"{D}/splits/fold{t}_test.txt") if l.strip()]
g3 = load_gts([f.replace('data/deft_v2', 'data/deft_v3') for f in files])
gts = {f: g3[f.replace('data/deft_v2', 'data/deft_v3')] for f in files}


def load(t_):
    out = {}
    for t in range(5):
        out.update({k.replace('data/deft_v3', 'data/deft_v2'): v for k, v in pickle.load(open(f"{R}/results/preds_{t_}_f{t}.pkl", 'rb')).items()})
    return out


preds, s1 = load(tag), load(s1tag)
names = {5: 'red', 6: 'green', 7: 'yellow'}
rows = []
maxrec = {c: [0, 0] for c in LED}
fpc = collections.Counter()
nfp_img = 0
for img in files:
    g = gts[img]
    g = g[np.isin(g[:, 0], LED)]
    pc, pf, pb = preds[img]
    kk = np.isin(pc, LED)
    pc, pf, pb = pc[kk], pf[kk], pb[kk]
    k = pf >= conf_min
    pc_, pb_ = pc[k], pb[k]
    c1, f1, b1 = s1[img]
    b1_ = b1[np.isin(c1, [5, 6, 7, 9]) & (f1 >= 0.02)]
    H, W = cv2.imread(img).shape[:2]
    for gi in range(len(g)):
        c, box = int(g[gi, 0]), g[gi, 1:]
        size640 = np.sqrt(box[2] * W * box[3] * H) * 640.0 / max(W, H)
        out = 'miss'
        maxrec[c][1] += 1
        if len(pb):
            iall = iou_mat(box[None], pb)[0]
            if ((iall >= 0.5) & (pc == c)).any():
                maxrec[c][0] += 1
        if len(pb_):
            ious = iou_mat(box[None], pb_)[0]
            if ((ious >= 0.5) & (pc_ == c)).any():
                out = 'correct'
            elif ((ious >= 0.5) & (pc_ != c)).any():
                out = 'colour'
            elif (ious >= 0.1).any():
                out = 'loc'
        prop = bool(len(b1_) and (iou_mat(box[None], b1_)[0] >= 0.3).any())
        rows.append((c, size640, out, prop))
    # false alarms with score >= 0.3
    sel = np.where(pf >= 0.3)[0]
    for j in sel:
        gg = g
        same = gg[gg[:, 0] == pc[j]]
        if len(same) and (iou_mat(pb[j:j + 1], same[:, 1:])[0] >= 0.5).any():
            continue                                        # true positive or duplicate of a true positive (counted below)
        if len(gg):
            io = iou_mat(pb[j:j + 1], gg[:, 1:])[0]
            if ((io >= 0.5) & (gg[:, 0] != pc[j])).any():
                fpc[(pc[j], 'wrong colour on a real LED')] += 1
                continue
            if (io >= 0.1).any():
                fpc[(pc[j], 'poor box on a real LED')] += 1
                continue
        fpc[(pc[j], 'background')] += 1

print(f'system={tag} stage1={s1tag} conf_min={conf_min}  LED boxes={len(rows)}')
bins = [(0, 7), (7, 12), (12, 20), (20, 1e9)]
sels = [('all', lambda r: True)] + [(names[c], (lambda r, c=c: r[0] == c)) for c in LED] + \
    [(f'size {a}-{b if b < 1e8 else "inf"}', (lambda r, a=a, b=b: a <= r[1] < b)) for a, b in bins]
for title, sel in sels:
    rr = [r for r in rows if sel(r)]
    if not rr:
        continue
    cnt = collections.Counter(r[2] for r in rr)
    n = len(rr)
    print(f'{title:12s} n={n:4d}  correct {cnt["correct"]/n:5.1%}  colour {cnt["colour"]/n:5.1%}  loc {cnt["loc"]/n:5.1%}  miss {cnt["miss"]/n:5.1%}  | stage1 proposal recall {np.mean([r[3] for r in rr]):5.1%}')
print('maximum recall at IoU 0.5 (any score):', {names[c]: f'{maxrec[c][0]}/{maxrec[c][1]}={maxrec[c][0]/max(maxrec[c][1],1):.1%}' for c in LED})
print('false alarms with score >= 0.3 that are not a duplicate of a true positive (class, kind): count')
for k, v in sorted(fpc.items()):
    print('   ', names[k[0]], k[1], v)
# misses with proposal present vs absent
miss = [r for r in rows if r[2] in ('miss', 'loc', 'colour')]
print('lost GT LEDs:', len(miss), ' proposed by stage 1:', sum(r[3] for r in miss), ' not proposed:', sum(not r[3] for r in miss))
for a, b in bins:
    mm = [r for r in miss if a <= r[1] < b]
    if mm:
        print(f'   size {a}-{b if b < 1e8 else "inf"}: lost {len(mm)}  proposed {sum(r[3] for r in mm)}  by outcome', dict(collections.Counter(r[2] for r in mm)))
