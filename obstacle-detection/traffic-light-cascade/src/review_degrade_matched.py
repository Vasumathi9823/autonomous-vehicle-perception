"""Degradation results at the matched operating point (pooled precision 0.9 over the three states, per system and condition),
from the predictions saved by review_degrade.py (every 2nd frame of the BSTLD test video).  CPU only.
usage: python review_degrade_matched.py
"""
import os, json
import numpy as np
from review_common import OUT, test_files, frame_records, read_flags, binned, load
from predict_cache import load_gts
from review_matched import thr_at_precision
from review_degrade import CONDS
from bstld_predict import score

if __name__ == '__main__':
    files = test_files(step=2)
    gts = load_gts(files)
    loc = json.load(open(f"{OUT}/degrade.json")) if os.path.exists(f"{OUT}/degrade.json") else {}
    res = {}
    for cond in CONDS:
        if not os.path.exists(f"{OUT}/degrade_{cond}.pkl"):
            continue
        d = load(f"degrade_{cond}")
        res[cond] = {'located_all': loc.get(cond, {}).get('located_all')}
        for name in ('plain', 'two'):
            pr = d[name]
            s = score(pr, files)
            t = thr_at_precision(frame_records(pr, gts), 0.9)
            rows = read_flags(pr, gts, conf=t)
            small = rows[(rows[:, 0] >= 4) & (rows[:, 0] < 8)]
            res[cond][name] = {'mAP50_3states': s['mAP50_3states'], 'AP50': s['AP50'], 'threshold': t, 'read_all': float(rows[:, 2].mean()),
                               'read_4_8px': float(small[:, 2].mean()), 'n_4_8px': int(len(small)), 'by_lamp': binned(rows, 0)}
        r = res[cond]
        print(f"{cond:9s} mAP3 plain {r['plain']['mAP50_3states']:.3f} two {r['two']['mAP50_3states']:.3f} | read 4-8 px plain "
              f"{r['plain']['read_4_8px']:.3f} two {r['two']['read_4_8px']:.3f} | read all {r['plain']['read_all']:.3f} {r['two']['read_all']:.3f}"
              f" | located {r['located_all']}", flush=True)
    json.dump(res, open(f"{OUT}/degrade_matched.json", 'w'), indent=1)
