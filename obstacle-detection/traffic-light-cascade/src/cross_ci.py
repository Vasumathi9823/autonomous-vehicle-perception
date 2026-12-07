"""Two level bootstrap (150 frame blocks of the test video + training runs, 2,000 resamples) for comparisons between systems:
mAP over the three states (threshold free) and recall at precision 0.9 (threshold re-estimated in every resample) of lamps of
4 to 8 and 3 to 5 pixels. Run k of one system is paired with run k of the other. Test frames only, nothing is tuned.
usage: python cross_ci.py -> EffDet/results/next/cross_ci.json"""
import json, pickle
import numpy as np
from review_common import test_files, frame_records
from predict_cache import load_gts
from ap_eval import compute_ap
import bstld_cascade as BC
from seed_summary import files_for
from d80_ci import per_block, thr_from, BLOCK, OUT

files = test_files(); gts = load_gts(files)
nb = int(np.ceil(len(files) / BLOCK)); blocks = [files[i * BLOCK:(i + 1) * BLOCK] for i in range(nb)]; allp = np.arange(nb)

def load(kind, q, k):
    pp, pj, cp, cj = files_for(q, k)
    if kind == 'plain':
        return pickle.load(open(pp, 'rb'))
    return BC.assemble(pickle.load(open(cp, 'rb')), 20, 0.02, float(json.load(open(cj))['beta']))[0]

def ap_blocks(pr):
    rec = frame_records(pr, gts)
    return [[(np.concatenate([rec[p][c][0] for p in bl]), np.concatenate([rec[p][c][1] for p in bl]).astype(float),
              sum(rec[p][c][2] for p in bl)) for bl in blocks] for c in (0, 1, 2)]

def map3(apb, pick):
    aps = []
    for c in (0, 1, 2):
        f = np.concatenate([apb[c][j][0] for j in pick]); t = np.concatenate([apb[c][j][1] for j in pick]); n = sum(apb[c][j][2] for j in pick)
        o = np.argsort(-f, kind='stable'); t = t[o]; tpc, fpc = np.cumsum(t), np.cumsum(1 - t)
        aps.append(compute_ap(tpc / n, tpc / np.maximum(tpc + fpc, 1e-12))[0] if len(t) else 0.0)
    return float(np.mean(aps))

def rec(D, pick, lo, hi):
    thr = thr_from([D[0][i] for i in pick]); L = np.concatenate([D[1][i] for i in pick]); m = (L[:, 0] >= lo) & (L[:, 0] < hi)
    return float(((L[m, 1] >= thr) & (L[m, 1] > 0)).mean())

S = {}
for kind, q in (('plain', 1280), ('cascade', 1280), ('cascade', 960), ('cascade', 640), ('plain', 960)):
    S[(kind, q)] = []
    for k in (0, 1, 2):
        pr = load(kind, q, k)
        S[(kind, q)].append({'ap': ap_blocks(pr), 'rb': per_block(pr, gts, files, blocks)})
    print('loaded', kind, q, flush=True)

def stats(a, pick):
    return {'mAP': map3(a['ap'], pick), 'r48': rec(a['rb'], pick, 4, 8), 'r35': rec(a['rb'], pick, 3, 5)}

pairs = [(('cascade', 1280), ('plain', 1280)), (('cascade', 960), ('plain', 1280)), (('cascade', 640), ('plain', 1280)), (('cascade', 960), ('plain', 960))]
res = {}
rng = np.random.default_rng(0)
picks = [(rng.integers(0, nb, nb), rng.integers(0, 3, 3)) for _ in range(2000)]
for A, Bs in pairs:
    pt = [{n: stats(S[A][k], allp)[n] - stats(S[Bs][k], allp)[n] for n in ('mAP', 'r48', 'r35')} for k in range(3)]
    bo = {n: [] for n in ('mAP', 'r48', 'r35')}
    for pick, runs in picks:
        dd = [None] * 3
        for k in set(runs.tolist()):
            sa, sb = stats(S[A][k], pick), stats(S[Bs][k], pick)
            dd[k] = {n: sa[n] - sb[n] for n in bo}
        for n in bo:
            bo[n].append(np.mean([dd[r][n] for r in runs]))
    key = f"{A[0]}{A[1]} - {Bs[0]}{Bs[1]}"
    res[key] = {n: {'per_run': [p[n] for p in pt], 'mean': float(np.mean([p[n] for p in pt])),
                    'ci95': [float(np.percentile(bo[n], 2.5)), float(np.percentile(bo[n], 97.5))]} for n in bo}
    print(key, ' | '.join(f"{n} mean {100*v['mean']:+.1f} [{100*v['ci95'][0]:+.1f}, {100*v['ci95'][1]:+.1f}] runs {[round(100*x,1) for x in v['per_run']]}" for n, v in res[key].items()), flush=True)
json.dump(res, open(f"{OUT}/cross_ci.json", 'w'), indent=1)
