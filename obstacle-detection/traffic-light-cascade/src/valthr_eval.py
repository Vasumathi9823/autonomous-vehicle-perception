"""Operating point set on the VALIDATION drives, applied unchanged to the test video.

For each system the confidence threshold that gives a pooled precision of 0.9 over the three states on the validation drives is
applied to the test video. On the test video the precision is then measured (it is no longer exactly 0.9), and the recall of the
lamps of 3 to 5, 4 to 8 and 5 to 8 pixels and d80 are computed. The threshold does not depend on the test frames, so a block
bootstrap of the test frames (150 frames, 2,000 resamples) with the threshold kept fixed gives a valid interval.
Runs with cached validation predictions of the plain detector only (first run, seed 0).
usage: python valthr_eval.py  -> EffDet/results/next/valthr_eval.json
"""
import glob, json, pickle
import numpy as np
from review_common import R, test_files, frame_records
from review_matched import thr_at_precision
from predict_cache import load_gts
import bstld_cascade as BC
from seed_summary import files_for, d80
from d80_ci import per_block, BLOCK, OUT

vfiles = sorted(q.replace(chr(92), "/") for q in glob.glob(f"{R}/data/bstld/val/images/*.png"))
vgts = load_gts(vfiles)
files = test_files(); gts = load_gts(files)
nb = int(np.ceil(len(files) / BLOCK)); blocks = [files[i * BLOCK:(i + 1) * BLOCK] for i in range(nb)]; allp = np.arange(nb)


def prec_at(det, pick, thr):
    f = np.concatenate([det[i][0] for i in pick]); t = np.concatenate([det[i][1] for i in pick])
    m = f >= thr
    return float(t[m].mean()) if m.any() else float('nan')


def rec_at(lam, pick, thr, lo, hi):
    L = np.concatenate([lam[i] for i in pick]); m = (L[:, 0] >= lo) & (L[:, 0] < hi)
    return float(((L[m, 1] >= thr) & (L[m, 1] > 0)).mean())


def d80_at(lam, pick, thr):
    L = np.concatenate([lam[i] for i in pick])
    return d80(np.stack([L[:, 0], L[:, 0], (L[:, 1] >= thr) & (L[:, 1] > 0)], 1).astype(float))


res = {}
for q in (640, 960, 1280):
    pp, pj, cp, cj = files_for(q, 0)
    beta = float(json.load(open(cj))['beta'])
    val = {'plain': pickle.load(open(f"{R}/results/bstld_n{q}_val.pkl", 'rb')),
           'cascade': BC.assemble(pickle.load(open(f"{R}/results/bstld_s2cache_s16_n{q}_val.pkl", 'rb')), 20, 0.02, beta)[0]}
    test = {'plain': pickle.load(open(pp, 'rb')), 'cascade': BC.assemble(pickle.load(open(cp, 'rb')), 20, 0.02, beta)[0]}
    thr = {k: thr_at_precision(frame_records(v, vgts), 0.9) for k, v in val.items()}
    blk = {k: per_block(v, gts, files, blocks) for k, v in test.items()}
    r = {'threshold_val': thr}
    for k in ('plain', 'cascade'):
        det, lam = blk[k]
        r[k] = {'test_precision': prec_at(det, allp, thr[k]), 'd80': d80_at(lam, allp, thr[k]),
                **{f"recall_{a}_{b}": rec_at(lam, allp, thr[k], a, b) for a, b in ((3, 5), (4, 8), (5, 8), (8, 1000))}}
    rng = np.random.default_rng(0)
    boot = {n: [] for n in ('d_prec', 'd_3_5', 'd_4_8', 'd_5_8', 'gain_dist')}
    for b in range(2000):
        pick = rng.integers(0, nb, nb)
        (dp, lp), (dc, lc) = blk['plain'], blk['cascade']
        boot['d_prec'].append(prec_at(dc, pick, thr['cascade']) - prec_at(dp, pick, thr['plain']))
        for a, bb, n in ((3, 5, 'd_3_5'), (4, 8, 'd_4_8'), (5, 8, 'd_5_8')):
            boot[n].append(rec_at(lc, pick, thr['cascade'], a, bb) - rec_at(lp, pick, thr['plain'], a, bb))
        boot['gain_dist'].append(d80_at(lp, pick, thr['plain']) / d80_at(lc, pick, thr['cascade']) - 1)
    r['ci95'] = {n: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for n, v in boot.items()}
    r['gain_dist_point'] = r['plain']['d80'] / r['cascade']['d80'] - 1
    res[str(q)] = r
    print(q, 'val thresholds', {k: round(v, 3) for k, v in thr.items()}, flush=True)
    for k in ('plain', 'cascade'):
        print('   ', k, {a: round(v, 3) for a, v in r[k].items()}, flush=True)
    print('    CI', {n: [round(100 * x, 1) for x in v] for n, v in r['ci95'].items()}, '| distance gain %.1f%%' % (100 * r['gain_dist_point']), flush=True)
json.dump(res, open(f"{OUT}/valthr_eval.json", 'w'), indent=1)
