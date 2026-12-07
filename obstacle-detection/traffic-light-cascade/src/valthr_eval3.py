"""valthr_eval.py for all three training runs: operating point set on the VALIDATION drives, applied unchanged to the test video.

For each width q and run k, the threshold at a pooled precision of 0.9 on the validation drives is applied to the test video,
for the plain detector and for the cascade (K = 20, tau1 = 0.02, beta of that run). Reported: test precision, recall of the lamps
of 4 to 8 and 3 to 5 pixels, d80, and the distance gain (mean d80 plain / mean d80 cascade - 1).
Interval: two level bootstrap, 150 frame blocks of the test video (paired) and the three runs drawn with replacement, 2,000
resamples; the thresholds are fixed (they do not depend on the test frames). Needs results/bstld_n{q}_seed{k}_val.pkl
(bstld_predict.py ... val). Test frames only, nothing is tuned on them.
usage: python valthr_eval3.py -> EffDet/results/next/valthr_eval3.json
"""
import glob, json, pickle
import numpy as np
from review_common import R, test_files, frame_records
from review_matched import thr_at_precision
from predict_cache import load_gts
import bstld_cascade as BC
from seed_summary import files_for, d80
from d80_ci import per_block, BLOCK, OUT

vfiles = sorted(q.replace(chr(92), "/") for q in glob.glob(f"{R}/data/bstld/val/images/*.png")); vgts = load_gts(vfiles)
files = test_files(); gts = load_gts(files)
nb = int(np.ceil(len(files) / BLOCK)); blocks = [files[i * BLOCK:(i + 1) * BLOCK] for i in range(nb)]; allp = np.arange(nb)


def at_thr(D, pick, thr):
    det, lam = D
    f = np.concatenate([det[i][0] for i in pick]); t = np.concatenate([det[i][1] for i in pick])
    L = np.concatenate([lam[i] for i in pick]); hit = (L[:, 1] >= thr) & (L[:, 1] > 0)
    r = lambda lo, hi: float(hit[(L[:, 0] >= lo) & (L[:, 0] < hi)].mean())
    return np.array([float(t[f >= thr].mean()) if (f >= thr).any() else np.nan, r(4, 8), r(3, 5),
                     d80(np.stack([L[:, 0], L[:, 0], hit], 1).astype(float))])


res = {}
rng = np.random.default_rng(0)
B = [(rng.integers(0, nb, nb), rng.integers(0, 3, 3)) for _ in range(2000)]
for q in (640, 960, 1280):
    runs = []
    for k in (0, 1, 2):
        pp, pj, cp, cj = files_for(q, k)
        beta = float(json.load(open(cj))['beta'])
        vsuf = '' if k == 0 else f'_seed{k}'
        val = {'plain': pickle.load(open(f"{R}/results/bstld_n{q}{vsuf}_val.pkl", 'rb')),
               'cascade': BC.assemble(pickle.load(open(f"{R}/results/bstld_s2cache_s16_n{q}{vsuf}_val.pkl", 'rb')), 20, 0.02, beta)[0]}
        test = {'plain': pickle.load(open(pp, 'rb')), 'cascade': BC.assemble(pickle.load(open(cp, 'rb')), 20, 0.02, beta)[0]}
        thr = {s: thr_at_precision(frame_records(v, vgts), 0.9) for s, v in val.items()}
        runs.append({'thr': thr, 'blk': {s: per_block(v, gts, files, blocks) for s, v in test.items()}})
    pt = np.array([[at_thr(r['blk'][s], allp, r['thr'][s]) for s in ('plain', 'cascade')] for r in runs])   # run x system x measure
    bo = []
    for pick, rr in B:
        v = {k: np.array([at_thr(runs[k]['blk'][s], pick, runs[k]['thr'][s]) for s in ('plain', 'cascade')]) for k in set(rr.tolist())}
        m = np.mean([v[k] for k in rr], 0)
        bo.append(np.concatenate([m[1, :3] - m[0, :3], [m[0, 3] / m[1, 3] - 1]]))
    bo = np.array(bo); mp = pt.mean(0)
    d = np.concatenate([mp[1, :3] - mp[0, :3], [mp[0, 3] / mp[1, 3] - 1]])
    ci = [[float(np.nanpercentile(bo[:, i], 2.5)), float(np.nanpercentile(bo[:, i], 97.5))] for i in range(4)]
    res[str(q)] = {'thresholds_val': [r['thr'] for r in runs], 'per_run_plain_cascade_prec_r48_r35_d80': pt.tolist(),
                   'diff_cascade_minus_plain_prec_r48_r35_distgain': d.tolist(), 'ci95': ci}
    print(q, 'per run test precision plain/cascade', [[round(x, 3) for x in pt[k, :, 0]] for k in range(3)],
          '| r48', [[round(x, 3) for x in pt[k, :, 1]] for k in range(3)], '| d80', [[round(x, 2) for x in pt[k, :, 3]] for k in range(3)], flush=True)
    print('   cascade - plain (mean of runs): ' + ' | '.join(f"{n} {100*d[i]:+.1f} [{100*ci[i][0]:+.1f}, {100*ci[i][1]:+.1f}]"
                                                         for i, n in enumerate(('precision', 'r48', 'r35', 'distance gain %'))), flush=True)
json.dump(res, open(f"{OUT}/valthr_eval3.json", 'w'), indent=1)
