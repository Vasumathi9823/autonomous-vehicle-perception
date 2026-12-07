"""Same two level bootstrap as d80_ci.py (150 frame blocks + training runs, 2,000 resamples) for the recall gain at precision 0.9
on lamps of 4 to 8 pixels (contribution 3 of the paper) and on lamps of 3 to 5 pixels. Test frames only.
usage: python recall48_ci.py   -> EffDet/results/next/recall48_ci.json"""
import json, pickle
import numpy as np
from d80_ci import per_block, thr_from, BLOCK, NB_RES, OUT
from review_common import test_files
from predict_cache import load_gts
import bstld_cascade as BC
from seed_summary import files_for

def rec_from(det, lam, pick, lo, hi):
    thr = thr_from([det[i] for i in pick])
    L = np.concatenate([lam[i] for i in pick])
    m = (L[:, 0] >= lo) & (L[:, 0] < hi)
    return float(((L[m, 1] >= thr) & (L[m, 1] > 0)).mean())

files = test_files(); gts = load_gts(files)
nb = int(np.ceil(len(files) / BLOCK)); blocks = [files[i * BLOCK:(i + 1) * BLOCK] for i in range(nb)]; allp = np.arange(nb)
res = {}
for q in (640, 960, 1280):
    data = []
    for k in (0, 1, 2):
        pp, pj, cp, cj = files_for(q, k)
        beta = float(json.load(open(cj))['beta'])
        data.append({'plain': per_block(pickle.load(open(pp, 'rb')), gts, files, blocks),
                     'cascade': per_block(BC.assemble(pickle.load(open(cp, 'rb')), 20, 0.02, beta)[0], gts, files, blocks)})
    for lo, hi in ((4, 8), (3, 5)):
        pt = [rec_from(*d['cascade'], allp, lo, hi) - rec_from(*d['plain'], allp, lo, hi) for d in data]
        rng = np.random.default_rng(0); g2, gf = [], []
        for b in range(NB_RES):
            pick = rng.integers(0, nb, nb); runs = rng.integers(0, 3, 3)
            dd = [rec_from(*d['cascade'], pick, lo, hi) - rec_from(*d['plain'], pick, lo, hi) for d in data]
            gf.append(np.mean(dd)); g2.append(np.mean([dd[r] for r in runs]))
        g2, gf = np.array(g2), np.array(gf)
        r = {'gain_per_run': pt, 'gain_mean': float(np.mean(pt)), 'ci95_frames_and_runs': [float(np.percentile(g2, 2.5)), float(np.percentile(g2, 97.5))],
             'ci95_frames_only': [float(np.percentile(gf, 2.5)), float(np.percentile(gf, 97.5))], 'share_le_0': float((g2 <= 0).mean())}
        res[f"{q}_{lo}_{hi}"] = r
        print(q, f"{lo}-{hi} px", 'gain per run', [round(100 * x, 1) for x in pt], '| mean %.1f pts' % (100 * r['gain_mean']),
              '| CI frames and runs [%.1f, %.1f]' % tuple(100 * np.array(r['ci95_frames_and_runs'])),
              '| CI frames only [%.1f, %.1f]' % tuple(100 * np.array(r['ci95_frames_only'])), '| P(<=0) %.3f' % r['share_le_0'], flush=True)
json.dump(res, open(f"{OUT}/recall48_ci.json", 'w'), indent=1)
