"""Read fraction per lamp diameter at a matched operating point.

The paper figure counted a light as read by the two step scheme when the second step confidence s2 >= 0.25, while the system outputs the
fused score s2 * s1**beta, and the whole frame detector was thresholded on its own confidence. Fixed thresholds on differently scaled
scores are not comparable. Here every system is thresholded at the score where its pooled precision over the three states (IoU 0.5)
equals P, and the read fraction (recall) per lamp diameter bin is reported at that score.  BSTLD test video, CPU only.
usage: python review_matched.py
"""
import json, pickle, os
import numpy as np
from review_common import R, OUT, test_files, frame_records, read_flags, binned, load
from predict_cache import load_gts
import bstld_cascade as BC


def thr_at_precision(rec, P):
    f = np.concatenate([r[c][0] for r in rec.values() for c in (0, 1, 2)])
    t = np.concatenate([r[c][1] for r in rec.values() for c in (0, 1, 2)]).astype(float)
    o = np.argsort(-f); f, t = f[o], t[o]
    prec = np.cumsum(t) / np.arange(1, len(t) + 1)
    ok = np.where(prec >= P)[0]
    return float(f[ok.max()]) if len(ok) else 1.0


if __name__ == '__main__':
    files = test_files()
    gts = load_gts(files)
    S = {f"plain{q}": pickle.load(open(f"{R}/results/bstld_n{q}_test.pkl", 'rb')) for q in (640, 960, 1280)}
    for q in (640, 960, 1280):
        cache = pickle.load(open(f"{R}/results/bstld_s2cache_s16_n{q}_test.pkl", 'rb'))
        S[f"two{q}"] = BC.assemble(cache, 20, 0.02, 0.5)[0]
        S[f"two{q}_beta0"] = BC.assemble(cache, 20, 0.02, 0.0)[0]
    for extra in ('bstld_s960',):
        if os.path.exists(f"{R}/results/{extra}_test.pkl"):
            S['plain_s960'] = pickle.load(open(f"{R}/results/{extra}_test.pkl", 'rb'))
    if os.path.exists(f"{OUT}/sahi_n640.pkl"):
        S['sahi640'] = load('sahi_n640')
    res = {}
    for k, pr in S.items():
        rec = frame_records(pr, gts)
        res[k] = {}
        for P in (0.9, 0.8):
            t = thr_at_precision(rec, P)
            rows = read_flags(pr, gts, conf=t)
            res[k][f"P{P}"] = {'threshold': t, 'read_all': float(rows[:, 2].mean()), 'by_lamp': binned(rows, 0)}
        rows = read_flags(pr, gts, conf=0.25)
        res[k]['conf0.25'] = {'read_all': float(rows[:, 2].mean()), 'by_lamp': binned(rows, 0)}
        for key in ('P0.9', 'conf0.25'):
            r = res[k][key]
            print(f"{k:14s} {key:8s} thr {r.get('threshold', 0.25):.3f} all {r['read_all']:.3f} |",
                  ' '.join(f"{b['bin']}:{b['read']:.2f}" for b in r['by_lamp'] if b['read'] is not None), flush=True)
    json.dump(res, open(f"{OUT}/matched_precision.json", 'w'), indent=1)
