"""Dataset-wide label audit with out-of-fold detectors (Phase 1: descriptive).
Fold j frames (one copy per source frame) are scored by the detector that never saw fold j (base_y11n_f{j} excluded
folds j and j+1).  Per-class self-confidence thresholds tau_c are estimated from the data (mean confidence of detections
agreeing with an annotation of class c, i.e. confident learning).
Flag types: missing (confident detection, no annotation), confusion (confident detection of c' on an annotation of c),
unsupported (annotation with no detection of any class, IoU>=0.3, conf>=0.05).
Writes results/audit_flags.csv and results/audit_global.json"""
import os, sys, json, pickle, collections, csv
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from predict_cache import predict_list, load_gts
from ap_eval import iou_mat
R = r"<PROJECT_ROOT>\Revision_2026"
NAMES = ['3way', '4way', 'stop', 'pedx', 'car', 'red', 'green', 'yellow', 'slow', 'tlight']

rows = []
per = {}
for j in range(5):
    files = [l.strip() for l in open(f"{R}/data/deft_clean/splits/fold{j}_test.txt") if l.strip()]
    pf_ = f"{R}/results/preds_base_f{j}.pkl"
    preds = pickle.load(open(pf_, 'rb'))
    per[j] = (preds, load_gts(files))
confs = collections.defaultdict(list)
for j, (preds, gts) in per.items():
    for p, g in gts.items():
        pc, pf, pb = preds[p]
        for x in g:
            c = int(x[0]); sel = np.where(pc == c)[0]
            if len(sel):
                ious = iou_mat(x[None, 1:], pb[sel])[0]
                ok = np.where(ious >= 0.5)[0]
                if len(ok):
                    confs[c].append(pf[sel][ok].max())
tau = {c: float(np.mean(v)) for c, v in confs.items() if len(v) >= 5}
print('tau_c', {NAMES[c]: round(v, 3) for c, v in tau.items()})
cnt = collections.Counter(); ngt = collections.Counter()
for j, (preds, gts) in per.items():
    for p, g in gts.items():
        pc, pf, pb = preds[p]
        for x in g:
            ngt[NAMES[int(x[0])]] += 1
        M = iou_mat(g[:, 1:], pb) if len(g) and len(pc) else np.zeros((len(g), len(pc)))
        for k in range(len(pc)):
            c = int(pc[k])
            if c not in tau or pf[k] < tau[c]:
                continue
            col = M[:, k] if len(g) else np.zeros(0)
            if len(g) == 0 or col.max() < 0.3:
                cnt[f'missing_{NAMES[c]}'] += 1
                rows.append((j, p, 'missing', NAMES[c], '', float(pf[k]), *pb[k]))
            else:
                i = int(col.argmax())
                if col[i] >= 0.5 and int(g[i, 0]) != c:
                    ci = int(g[i, 0])
                    support = ((pc == ci) & (M[i] >= 0.5) & (pf >= tau.get(ci, 9))).any()
                    if not support:
                        cnt[f'confusion_{NAMES[ci]}->{NAMES[c]}'] += 1
                        rows.append((j, p, 'confusion', NAMES[c], NAMES[ci], float(pf[k]), *pb[k]))
        for i, x in enumerate(g):
            ci = int(x[0])
            if len(pc) == 0 or ((M[i] >= 0.3) & (pf >= 0.05)).sum() == 0:
                cnt[f'unsupported_{NAMES[ci]}'] += 1
                rows.append((j, p, 'unsupported', '', NAMES[ci], 0.0, *x[1:]))
with open(f"{R}/results/audit_flags.csv", 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['fold', 'image', 'type', 'pred_class', 'gt_class', 'conf', 'x', 'y', 'w', 'h'])
    w.writerows(rows)
json.dump({'tau': {NAMES[c]: v for c, v in tau.items()}, 'counts': dict(cnt), 'n_gt': dict(ngt)},
          open(f"{R}/results/audit_global.json", 'w'), indent=1)
for k, v in sorted(cnt.items(), key=lambda kv: -kv[1]):
    print(k, v)
print('GT per class', dict(ngt))
