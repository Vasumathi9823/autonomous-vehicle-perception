"""mAP intervals with states that have no ground truth in a resample left out (as the evaluator does with nanmean).

Why: the 154 yellow test lights of BSTLD lie in only 4 of the 56 blocks of 150 frames (11, 40, 3 and 100 lights), so about 2% of
the resamples contain no yellow light. cross_ci.py and p2_compare.py then computed the yellow AP from recall 0/0 (undefined),
which corrupts the tails of the mAP intervals. Here the AP of a state without lights in a resample is NaN and the mean is taken
over the states present. Also reported: mAP over red and green only (spread over many blocks) and the AP of yellow alone.
Same blocks, same 2,000 resamples (seed 0), same pairing and two level scheme as cross_ci.py / p2_compare.py. Test frames only.
usage: python map_ci_fix.py -> EffDet/results/next/map_ci_fix.json
"""
import json, pickle
import numpy as np
from review_common import R, test_files, frame_records
from predict_cache import load_gts
from ap_eval import compute_ap
import bstld_cascade as BC
from seed_summary import files_for
from d80_ci import BLOCK, OUT

files = test_files(); gts = load_gts(files)
nb = int(np.ceil(len(files) / BLOCK)); blocks = [files[i * BLOCK:(i + 1) * BLOCK] for i in range(nb)]; allp = np.arange(nb)


def ap_blocks(pr):
    rec = frame_records(pr, gts)
    return [[(np.concatenate([rec[p][c][0] for p in bl]), np.concatenate([rec[p][c][1] for p in bl]).astype(float),
              sum(rec[p][c][2] for p in bl)) for bl in blocks] for c in (0, 1, 2)]


def aps(apb, pick):
    out = []
    for c in (0, 1, 2):
        n = sum(apb[c][j][2] for j in pick)
        if n == 0:
            out.append(np.nan); continue
        f = np.concatenate([apb[c][j][0] for j in pick]); t = np.concatenate([apb[c][j][1] for j in pick])
        o = np.argsort(-f, kind='stable'); t = t[o]; tpc, fpc = np.cumsum(t), np.cumsum(1 - t)
        out.append(compute_ap(tpc / n, tpc / np.maximum(tpc + fpc, 1e-12))[0] if len(t) else 0.0)
    a = np.array(out)
    return np.array([np.nanmean(a), np.nanmean(a[:2]), a[2]])       # mAP over the states present, red+green, yellow


def casc(cp, cj):
    return BC.assemble(pickle.load(open(cp, 'rb')), 20, 0.02, float(json.load(open(cj))['beta']))[0]


S = {}
for q in (640, 960, 1280):
    S[f'plain{q}'], S[f'casc{q}'] = [], []
    for k in (0, 1, 2):
        pp, pj, cp, cj = files_for(q, k)
        S[f'plain{q}'].append(ap_blocks(pickle.load(open(pp, 'rb'))))
        S[f'casc{q}'].append(ap_blocks(casc(cp, cj)))
S['p2'] = [ap_blocks(pickle.load(open(f"{R}/results/bstld_p2_1280_test.pkl", 'rb')))]
S['p2casc'] = [ap_blocks(casc(f"{R}/results/bstld_s2cache_s16_p2_1280_test.pkl", f"{R}/EffDet/results/bstld_cascade_s16_p2_1280.json"))]
print('loaded', flush=True)

rng = np.random.default_rng(0)
B = [(rng.integers(0, nb, nb), rng.integers(0, 3, 3)) for _ in range(2000)]
point = {s: np.array([aps(a, allp) for a in v]) for s, v in S.items()}
boot = {s: np.full((len(B), len(v), 3), np.nan) for s, v in S.items()}
for b, (pick, runs) in enumerate(B):
    for s, v in S.items():
        for k in (set(runs.tolist()) if len(v) == 3 else {0}):
            boot[s][b, k] = aps(v[k], pick)


def agg(s, b=None):
    if b is None:
        return point[s].mean(0)
    v = boot[s][b]
    return v[B[b][1]].mean(0) if v.shape[0] == 3 else v[0]


pairs = [('casc640', 'plain640'), ('casc960', 'plain960'), ('casc1280', 'plain1280'), ('casc960', 'plain1280'), ('casc640', 'plain1280'),
         ('p2', 'plain1280'), ('p2casc', 'p2'), ('casc1280', 'p2'), ('p2casc', 'casc1280')]
res = {'point': {s: {'per_run_mAP_rg_yellow': point[s].tolist()} for s in S}, 'diff': {},
       'note': 'yellow lights in 4 of 56 blocks; share of resamples with no yellow light %.4f' % np.mean([sum(S['plain1280'][0][2][j][2] for j in p) == 0 for p, _ in B])}
for A, Bs in pairs:
    d = agg(A) - agg(Bs)
    bo = np.array([agg(A, b) - agg(Bs, b) for b in range(len(B))])
    ci = [[float(np.nanpercentile(bo[:, i], 2.5)), float(np.nanpercentile(bo[:, i], 97.5))] for i in range(3)]
    res['diff'][f"{A} - {Bs}"] = {'point_mAP_rg_yellow': d.tolist(), 'ci95_mAP_rg_yellow': ci}
    print(f"{A} - {Bs}: " + ' | '.join(f"{n} {100*d[i]:+.1f} [{100*ci[i][0]:+.1f}, {100*ci[i][1]:+.1f}]" for i, n in enumerate(('mAP', 'red+green', 'yellow'))), flush=True)
print(res['note'])
json.dump(res, open(f"{OUT}/map_ci_fix.json", 'w'), indent=1)
