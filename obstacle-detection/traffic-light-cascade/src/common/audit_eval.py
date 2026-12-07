"""How well did the learned out-of-fold audit (run on the ORIGINAL merged labels, without any provenance knowledge) find the
annotations that provenance tracing proves to be wrong?  Ground truth of 'wrong' = v1 box whose (coordinates, class) is
absent from the provenance-corrected v2 label file of the same image."""
import os, sys, csv, json, collections
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from ap_eval import iou_mat
R = r"<PROJECT_ROOT>\Revision_2026"
NAMES = ['3way', '4way', 'stop', 'pedx', 'car', 'red', 'green', 'yellow', 'slow', 'tlight']


def rd(p):
    return np.array([list(map(float, l.split())) for l in open(p) if l.strip()]).reshape(-1, 5)


flag = collections.defaultdict(set)      # image -> set of flagged v1-GT indices
for r in csv.DictReader(open(R + r"\results\audit_flags.csv")):
    if r['type'] == 'missing':
        continue
    p = r['image']
    stem = os.path.basename(p).rsplit('.', 1)[0]
    g = rd(f"{R}/data/deft_clean/labels/{stem}.txt")
    box = np.array([[float(r['x']), float(r['y']), float(r['w']), float(r['h'])]])
    gi = NAMES.index(r['gt_class'])
    for i in range(len(g)):
        if int(g[i, 0]) == gi and (iou_mat(box, g[i:i + 1, 1:])[0, 0] >= 0.5):
            flag[p].add(i)
tp = fp = fn = tn = 0
by_cls = collections.defaultdict(lambda: [0, 0, 0, 0])
for p in {k for k in flag} | set():
    pass
import glob
seen = set()
split_files = [l.strip() for t in range(5) for l in open(f"{R}/data/deft_clean/splits/fold{t}_test.txt")]
for p in split_files:
    stem = os.path.basename(p).rsplit('.', 1)[0]
    g1 = rd(f"{R}/data/deft_clean/labels/{stem}.txt"); g2 = rd(f"{R}/data/deft_v2/labels/{stem}.txt")
    for i, x in enumerate(g1):
        wrong = not any(int(y[0]) == int(x[0]) and np.allclose(y[1:], x[1:], atol=2e-3) for y in g2)
        fl = i in flag.get(p, set())
        c = NAMES[int(x[0])]
        k = (0 if wrong else 2) + (0 if fl else 1)   # 0 TP,1 FN,2 FP,3 TN
        by_cls[c][k] += 1
tot = [sum(v[k] for v in by_cls.values()) for k in range(4)]
def pr(v):
    tp_, fn_, fp_, tn_ = v
    return tp_ / max(1, tp_ + fp_), tp_ / max(1, tp_ + fn_)
print('annotations audited (unique test frames of all folds):', sum(tot))
print('wrong annotations (provenance truth):', tot[0] + tot[1], ' flagged:', tot[0] + tot[2], ' correctly flagged:', tot[0])
print('overall precision %.3f recall %.3f' % pr(tot))
out = {'overall': dict(zip(['tp', 'fn', 'fp', 'tn'], tot))}
for c, v in by_cls.items():
    if v[0] + v[1] > 0 or v[2] > 0:
        p_, r_ = pr(v); print(f"{c:7s} wrong={v[0]+v[1]:4d} flagged={v[0]+v[2]:4d} TP={v[0]:4d} precision={p_:.2f} recall={r_:.2f}")
        out[c] = dict(zip(['tp', 'fn', 'fp', 'tn'], v))
json.dump(out, open(R + r"\results\audit_eval.json", 'w'), indent=1)
