"""Cascade with the state detector as first stage (n) against the cascade with a one class signal head localizer as first stage (h),
same second stage (bstld_s2s16), same K = 20, score floor 0.02 and crop rule.  VALIDATION DRIVES ONLY, the test video is not read.

Decision rule, fixed before the results: the localizer is adopted at a width if, on the validation drives, it raises the recall at
precision 0.9 of the lamps of 4 to 8 pixels and does not lower the mAP over the three states.
usage: python fix_compare_val.py            -> EffDet/results/fix/compare_val.json
"""
import os, glob, json, pickle
import numpy as np
from review_common import R, read_flags, frame_records
from review_matched import thr_at_precision
from predict_cache import load_gts
from bstld_predict import score
import bstld_cascade as BC
from seed_summary import d80
from diag_small_val import diagnose, CATS

OUT = f"{R}/EffDet/results/fix"
BINS = [(3, 4), (4, 5), (5, 6), (6, 8), (4, 8), (8, 11), (11, 1000)]

if __name__ == '__main__':
    files = sorted(q.replace(chr(92), "/") for q in glob.glob(f"{R}/data/bstld/val/images/*.png"))
    gts = load_gts(files)
    res = {}
    for q in (640, 1280):
        for kind in ('n', 'h'):
            s1p = f"{R}/results/bstld_s1cache_bstld_{kind}{q}_val.pkl"
            s2p = f"{R}/results/bstld_s2cache_s16_{kind}{q}_val.pkl"
            cj = f"{R}/EffDet/results/bstld_cascade_s16_{kind}{q}.json"
            if not all(os.path.exists(f) for f in (s1p, s2p, cj)):
                print(q, kind, 'not available yet'); continue
            beta = float(json.load(open(cj))['beta'])
            cache = pickle.load(open(s2p, 'rb'))
            pr = BC.assemble(cache, 20, 0.02, beta)[0]
            thr = thr_at_precision(frame_records(pr, gts), 0.9)
            rows = read_flags(pr, gts, conf=thr)
            rec = {f"{a}-{b}": float(rows[(rows[:, 0] >= a) & (rows[:, 0] < b), 2].mean()) for a, b in BINS}
            out, _ = diagnose(pickle.load(open(s1p, 'rb')), cache, gts, beta)
            lam = np.array([o[0] for o in out]); cat = np.array([o[1] for o in out])
            m = (lam >= 4) & (lam < 8)
            r = {'beta': beta, 'mAP3_val': score(pr, files)['mAP50_3states'], 'threshold': thr, 'recall_all': float(rows[:, 2].mean()),
                 'recall': rec, 'd80': d80(rows), 'causes_4_8': {c: float((cat[m] == c).mean()) for c in CATS}}
            res[f"{kind}{q}"] = r
            print(f"{kind}{q} beta {beta} | val mAP {r['mAP3_val']:.3f} | thr {thr:.3f} | recall all {r['recall_all']:.3f} | " +
                  ' '.join(f"{k}:{v:.2f}" for k, v in rec.items()) + f" | d80 {r['d80']:.2f} | 4 to 8 px: " +
                  ' '.join(f"{c} {100 * v:.0f}%" for c, v in r['causes_4_8'].items()), flush=True)
        if f"n{q}" in res and f"h{q}" in res:
            a, b = res[f"n{q}"], res[f"h{q}"]
            ok = b['recall']['4-8'] > a['recall']['4-8'] and b['mAP3_val'] >= a['mAP3_val']
            res[f"decision_{q}"] = 'adopt localizer' if ok else 'keep state detector'
            print(q, 'decision on validation:', res[f"decision_{q}"], flush=True)
    json.dump(res, open(f"{OUT}/compare_val.json", 'w'), indent=1)
