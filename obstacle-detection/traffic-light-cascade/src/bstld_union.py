"""Does keeping the stage 1 detections next to the cascade detections help (large and medium lights, fewer lost)?
final = per class NMS over the union of  cascade detections  and  alpha * stage 1 detections.  alpha chosen on validation.
usage: python bstld_union.py S1_RUN TAG"""
import sys, glob, pickle, json
import numpy as np
R = "<PROJECT_ROOT>/Revision_2026"
sys.path.insert(0, R + "/EffDet/code"); sys.path.insert(0, R + "/code")
import cascade as C
import bstld_cascade as BC
from bstld_predict import score
from size_bins import score_bins
s1run, tag = sys.argv[1], sys.argv[2]


def union(pr_c, s1, alpha):
    out = {}
    for p in pr_c:
        ca, fa, ba = pr_c[p]
        c1, f1, b1 = s1[p]
        k = f1 >= 0.02
        c = np.concatenate([ca, c1[k]]); f = np.concatenate([fa, alpha * f1[k]]); b = np.concatenate([ba, b1[k]]) if (len(ba) or k.any()) else np.zeros((0, 4))
        keep = []
        for cl in range(4):
            idx = np.where(c == cl)[0]
            if len(idx):
                keep += [idx[i] for i in C.nms_class(b[idx], f[idx], 0.5)]
        keep = np.array(keep, int)
        out[p] = (c[keep], f[keep], b[keep]) if len(keep) else (np.zeros(0, int), np.zeros(0), np.zeros((0, 4)))
    return out


res = {}
for split in ('val', 'test'):
    files = sorted(q.replace(chr(92), "/") for q in glob.glob(f"{R}/data/bstld/{split}/images/*.png"))
    s1 = pickle.load(open(f"{R}/results/bstld_s1cache_{s1run}_{split}.pkl", 'rb'))
    cache = pickle.load(open(f"{R}/results/bstld_s2cache_{tag}_{split}.pkl", 'rb'))
    pr_c, nc = BC.assemble(cache, 20, 0.02, 0.5)
    res[split] = {}
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        pr = pr_c if alpha == 0.0 else union(pr_c, s1, alpha)
        s = score(pr, files)
        res[split][str(alpha)] = {'3st': s['mAP50_3states'], '4cls': s['mAP50_4cls'], 'w': s['mAP50_weighted']}
        if split == 'test':
            res[split][str(alpha)]['bins'] = {b: v['mAP50'] for b, v in score_bins(pr, files).items()}
        print(split, 'alpha', alpha, {k: (round(v, 3) if not isinstance(v, dict) else {a: round(b, 3) for a, b in v.items()}) for k, v in res[split][str(alpha)].items()}, flush=True)
json.dump(res, open(f"{R}/EffDet/results/bstld_union_{tag}.json", 'w'), indent=1)
