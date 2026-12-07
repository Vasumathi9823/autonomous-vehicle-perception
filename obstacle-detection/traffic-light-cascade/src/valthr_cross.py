"""Operating point from the VALIDATION drives (as valthr_eval3.py), cascades at 640 and 960 against the plain detector at 1280.
Per system and run: threshold at pooled precision 0.9 on validation, applied unchanged to the test video. Reported: test precision,
recall of 4 to 8 and 3 to 5 pixel lamps, d80, and the distance ratio d80(plain1280) / d80(cascade) - 1.
Two level bootstrap (150 frame blocks, paired; runs k of both systems drawn together with replacement), 2,000 resamples.
usage: python valthr_cross.py -> EffDet/results/next/valthr_cross.json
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
    return np.array([float(t[f >= thr].mean()), r(4, 8), r(3, 5), d80(np.stack([L[:, 0], L[:, 0], hit], 1).astype(float))])


def system(kind, q):
    out = []
    for k in (0, 1, 2):
        pp, pj, cp, cj = files_for(q, k); vs = '' if k == 0 else f'_seed{k}'
        if kind == 'plain':
            v, t = pickle.load(open(f"{R}/results/bstld_n{q}{vs}_val.pkl", 'rb')), pickle.load(open(pp, 'rb'))
        else:
            b = float(json.load(open(cj))['beta'])
            v = BC.assemble(pickle.load(open(f"{R}/results/bstld_s2cache_s16_n{q}{vs}_val.pkl", 'rb')), 20, 0.02, b)[0]
            t = BC.assemble(pickle.load(open(cp, 'rb')), 20, 0.02, b)[0]
        out.append((thr_at_precision(frame_records(v, vgts), 0.9), per_block(t, gts, files, blocks)))
    return out


S = {('plain', 1280): system('plain', 1280), ('cascade', 640): system('cascade', 640), ('cascade', 960): system('cascade', 960)}
rng = np.random.default_rng(0)
B = [(rng.integers(0, nb, nb), rng.integers(0, 3, 3)) for _ in range(2000)]
res = {}
for A in (('cascade', 640), ('cascade', 960)):
    Bs = ('plain', 1280)
    pa = np.mean([at_thr(d, allp, t) for t, d in S[A]], 0); pb = np.mean([at_thr(d, allp, t) for t, d in S[Bs]], 0)
    pt = np.concatenate([pa[:3] - pb[:3], [pb[3] / pa[3] - 1]])
    bo = []
    for pick, runs in B:
        va = {k: at_thr(S[A][k][1], pick, S[A][k][0]) for k in set(runs.tolist())}
        vb = {k: at_thr(S[Bs][k][1], pick, S[Bs][k][0]) for k in set(runs.tolist())}
        ma, mb = np.mean([va[k] for k in runs], 0), np.mean([vb[k] for k in runs], 0)
        bo.append(np.concatenate([ma[:3] - mb[:3], [mb[3] / ma[3] - 1]]))
    ci = np.nanpercentile(np.array(bo), [2.5, 97.5], axis=0)
    key = f"{A[0]}{A[1]} - plain1280"
    res[key] = {'point_prec_r48_r35_distgain': pt.tolist(), 'ci95': ci.T.tolist(), 'mean_d80': [float(pa[3]), float(pb[3])]}
    print(key, ' | '.join(f"{n} {100*pt[i]:+.1f} [{100*ci[0, i]:+.1f}, {100*ci[1, i]:+.1f}]" for i, n in enumerate(('precision', 'r48', 'r35', 'distance %'))),
          '| mean d80 %.2f vs %.2f' % (pa[3], pb[3]), flush=True)
json.dump(res, open(f"{OUT}/valthr_cross.json", 'w'), indent=1)
