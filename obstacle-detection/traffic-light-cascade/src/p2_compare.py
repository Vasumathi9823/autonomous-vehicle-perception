"""Stride 4 (P2 head) YOLO11n at 1280 against the plain detector and the cascade, on the BSTLD test video.

Systems (test predictions, paper protocol):
  plain1280   YOLO11n at 1280, runs 0, 1, 2              results/bstld_n1280[_seedk]_test.pkl
  casc1280    cascade, 1280 first stage, runs 0, 1, 2     (K = 20, tau1 = 0.02, beta from its json)
  casc960     cascade, 960 first stage, runs 0, 1, 2
  p2          YOLO11n with the P2 head at 1280, one run   results/bstld_p2_1280_test.pkl
  p2casc      cascade with the P2 detector as first stage and the unchanged second stage bstld_s2s16, one run
Measures: mAP over the three states (threshold free), recall of lamps of 4 to 8 and 3 to 5 pixels at a pooled precision of 0.9
and d80 (threshold re-estimated in every resample, as in d80_ci.py and cross_ci.py).
Bootstrap: 150 frame blocks of the test video (paired across systems), 2,000 resamples; a system with three runs is the mean of
three runs drawn with replacement, a system with one run (P2) has no run term, so its interval is narrower than a two level one.
Also: operating point set on the validation drives (as valthr_eval.py) for p2 and plain1280 run 0, and GFLOPs at 1280 x 736.
Test frames only, nothing is tuned on them.
usage: python p2_compare.py -> EffDet/results/next/p2_compare.json
"""
import json, pickle, glob
import numpy as np
from review_common import R, test_files, frame_records
from review_matched import thr_at_precision
from predict_cache import load_gts
import bstld_cascade as BC
from seed_summary import files_for, d80
from d80_ci import per_block, thr_from, BLOCK, OUT
from ap_eval import compute_ap

files = test_files(); gts = load_gts(files)
nb = int(np.ceil(len(files) / BLOCK)); blocks = [files[i * BLOCK:(i + 1) * BLOCK] for i in range(nb)]; allp = np.arange(nb)


def ap_blocks(pr):          # as in cross_ci.py (that module runs its bootstrap on import, so it is not imported)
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


def casc(cp, cj):
    return BC.assemble(pickle.load(open(cp, 'rb')), 20, 0.02, float(json.load(open(cj))['beta']))[0]


def prep(pr):
    return {'ap': ap_blocks(pr), 'rb': per_block(pr, gts, files, blocks)}


def stats(a, pick):
    det, lam = a['rb']
    thr = thr_from([det[i] for i in pick])
    L = np.concatenate([lam[i] for i in pick]); hit = (L[:, 1] >= thr) & (L[:, 1] > 0)
    r = lambda lo, hi: float(hit[(L[:, 0] >= lo) & (L[:, 0] < hi)].mean())
    return np.array([map3(a['ap'], pick), r(4, 8), r(3, 5), d80(np.stack([L[:, 0], L[:, 0], hit], 1).astype(float)), thr])


NAMES = ('mAP', 'r48', 'r35', 'd80', 'thr')
S = {'plain1280': [], 'casc1280': [], 'casc960': []}
for k in (0, 1, 2):
    pp, pj, cp, cj = files_for(1280, k)
    S['plain1280'].append(prep(pickle.load(open(pp, 'rb'))))
    S['casc1280'].append(prep(casc(cp, cj)))
    pp, pj, cp, cj = files_for(960, k)
    S['casc960'].append(prep(casc(cp, cj)))
p2 = pickle.load(open(f"{R}/results/bstld_p2_1280_test.pkl", 'rb'))
S['p2'] = [prep(p2)]
S['p2casc'] = [prep(casc(f"{R}/results/bstld_s2cache_s16_p2_1280_test.pkl", f"{R}/EffDet/results/bstld_cascade_s16_p2_1280.json"))]
print('loaded', {k: len(v) for k, v in S.items()}, flush=True)

point = {s: np.array([stats(a, allp) for a in v]) for s, v in S.items()}       # runs x measures
rng = np.random.default_rng(0)
B = [(rng.integers(0, nb, nb), rng.integers(0, 3, 3)) for _ in range(2000)]
boot = {s: np.zeros((len(B), len(v), len(NAMES))) for s, v in S.items()}
for b, (pick, runs) in enumerate(B):
    for s, v in S.items():
        for k in (set(runs.tolist()) if len(v) == 3 else {0}):
            boot[s][b, k] = stats(v[k], pick)
    if b % 200 == 0:
        print('resample', b, flush=True)


def agg(s, b=None):
    """mean over runs (all runs for the point estimate, resampled runs in resample b)"""
    if b is None:
        return point[s].mean(0)
    v = boot[s][b]
    return v[B[b][1]].mean(0) if v.shape[0] == 3 else v[0]


res = {'point': {s: {n: {'per_run': point[s][:, i].tolist(), 'mean': float(point[s][:, i].mean())} for i, n in enumerate(NAMES)} for s in S}}
pairs = [('p2', 'plain1280'), ('casc1280', 'p2'), ('casc960', 'p2'), ('p2casc', 'p2'), ('p2casc', 'casc1280'), ('p2casc', 'plain1280')]
res['diff'] = {}
for A, Bs in pairs:
    pa, pb = agg(A), agg(Bs)
    d = {n: float(pa[i] - pb[i]) for i, n in enumerate(NAMES[:3])}
    d['distance_gain'] = float(pb[3] / pa[3] - 1)                              # positive: A recognizes at a greater distance
    bo = np.array([[agg(A, b)[i] - agg(Bs, b)[i] for i in range(3)] + [agg(Bs, b)[3] / agg(A, b)[3] - 1] for b in range(len(B))])
    ci = {n: [float(np.nanpercentile(bo[:, i], 2.5)), float(np.nanpercentile(bo[:, i], 97.5))] for i, n in enumerate(('mAP', 'r48', 'r35', 'distance_gain'))}
    res['diff'][f"{A} - {Bs}"] = {'point': d, 'ci95': ci}
    print(f"{A} - {Bs}: " + ' | '.join(f"{n} {100*d[n]:+.1f} [{100*ci[n][0]:+.1f}, {100*ci[n][1]:+.1f}]" for n in ci), flush=True)
# run 0 only, frames only (P2 against the plain run trained with the same seed)
bo = np.array([boot['p2'][b, 0, :3] - boot['plain1280'][b, 0, :3] for b in range(len(B)) if 0 in B[b][1]])
# (boot['plain1280'][b, 0] is filled only when run 0 was drawn; about 70% of resamples)
res['p2 - plain1280 run0, frames only'] = {'point': (point['p2'][0, :3] - point['plain1280'][0, :3]).tolist(),
                                          'ci95': [[float(np.percentile(bo[:, i], 2.5)), float(np.percentile(bo[:, i], 97.5))] for i in range(3)],
                                          'n_resamples': int(len(bo))}
print('p2 - plain1280 run 0 (frames only):', [round(100 * x, 1) for x in res['p2 - plain1280 run0, frames only']['point']],
      [[round(100 * x, 1) for x in c] for c in res['p2 - plain1280 run0, frames only']['ci95']], flush=True)

# operating point from the validation drives: p2 and plain1280 run 0
vfiles = sorted(q.replace(chr(92), "/") for q in glob.glob(f"{R}/data/bstld/val/images/*.png")); vgts = load_gts(vfiles)
vt = {'p2': thr_at_precision(frame_records(pickle.load(open(f"{R}/results/bstld_p2_1280_val.pkl", 'rb')), vgts), 0.9),
      'plain1280': thr_at_precision(frame_records(pickle.load(open(f"{R}/results/bstld_n1280_val.pkl", 'rb')), vgts), 0.9)}


def at_thr(a, pick, thr):
    det, lam = a['rb']
    f = np.concatenate([det[i][0] for i in pick]); t = np.concatenate([det[i][1] for i in pick])
    L = np.concatenate([lam[i] for i in pick]); hit = (L[:, 1] >= thr) & (L[:, 1] > 0)
    r = lambda lo, hi: float(hit[(L[:, 0] >= lo) & (L[:, 0] < hi)].mean())
    return np.array([float(t[f >= thr].mean()), r(4, 8), r(3, 5), d80(np.stack([L[:, 0], L[:, 0], hit], 1).astype(float))])


vp = {s: at_thr(S[s][0], allp, vt[s]) for s in vt}
vb = np.array([at_thr(S['p2'][0], p, vt['p2'])[:3] - at_thr(S['plain1280'][0], p, vt['plain1280'])[:3] for p, _ in B])
res['val_threshold'] = {'thr': vt, 'test_precision_r48_r35_d80': {s: v.tolist() for s, v in vp.items()},
                        'diff_p2_minus_plain_ci95': [[float(np.percentile(vb[:, i], 2.5)), float(np.percentile(vb[:, i], 97.5))] for i in range(3)]}
print('validation thresholds', {s: round(v, 3) for s, v in vt.items()}, '| test precision, r48, r35, d80',
      {s: [round(x, 3) for x in v] for s, v in vp.items()}, '| p2 - plain CI (points)',
      [[round(100 * x, 1) for x in c] for c in res['val_threshold']['diff_p2_minus_plain_ci95']], flush=True)

# GFLOPs on the rectangular 1280 x 736 input used for the paper's table
try:
    import torch, thop, copy
    from ultralytics import YOLO
    g = {}
    for n, w in (('plain1280', f"{R}/runs/bstld_n1280/weights/best.pt"), ('p2', f"{R}/runs/bstld_p2_1280/weights/best.pt")):
        m = copy.deepcopy(YOLO(w).model).float().cpu().eval()
        g[n] = float(thop.profile(m, inputs=[torch.zeros(1, 3, 736, 1280)], verbose=False)[0] * 2 / 1e9)
    res['gflops_1280x736'] = g
    print('GFLOPs at 1280 x 736 (thop, x2)', {k: round(v, 2) for k, v in g.items()}, flush=True)
except Exception as e:
    print('GFLOPs failed', e, flush=True)
json.dump(res, open(f"{OUT}/p2_compare.json", 'w'), indent=1)
