"""Training seed variation on the BSTLD test video.

Seed 0 is the run of the paper. Seeds 1 and 2 repeat each training with only the seed changed (train_from_args.py).
The cascade of seed k pairs the first stage of seed k with the second stage of seed k, with the scoring exponent chosen on the
validation drives as in the paper (bstld_cascade.py eval). For every system and seed: mAP over the three states, recall at the
operating point of precision 0.9 for lamps of 4 to 5 and 6 to 8 pixels, and the lamp diameter at which the recall reaches 80 %
(linear interpolation between the mean diameters of the bins, as in the paper). Writes EffDet/results/seeds/seed_summary.json and prints a table.
usage: python seed_summary.py
"""
import os, json, pickle
import numpy as np
from review_common import R, test_files, read_flags, frame_records
from predict_cache import load_gts
from review_matched import thr_at_precision
import bstld_cascade as BC

OUT = f"{R}/EffDet/results/seeds"
EL = [3, 4, 5, 6, 8, 11, 16, 24, 60]


def files_for(q, k):
    if k == 0:
        return (f"{R}/results/bstld_n{q}_test.pkl", f"{R}/EffDet/results/bstld_n{q}_test.json",
                f"{R}/results/bstld_s2cache_s16_n{q}_test.pkl", f"{R}/EffDet/results/bstld_cascade_s16_n{q}.json")
    return (f"{R}/results/bstld_n{q}_seed{k}_test.pkl", f"{R}/EffDet/results/bstld_n{q}_seed{k}_test.json",
            f"{R}/results/bstld_s2cache_s16_n{q}_seed{k}_test.pkl", f"{R}/EffDet/results/bstld_cascade_s16_n{q}_seed{k}.json")


def d80(rows):
    """lamp diameter at which the recall reaches 0.8, linear interpolation between the mean diameters of the bins"""
    xs, ys = [], []
    for a, b in zip(EL[:-1], EL[1:]):
        m = (rows[:, 0] >= a) & (rows[:, 0] < b)
        if m.sum() >= 40:
            xs.append(float(rows[m, 0].mean())); ys.append(float(rows[m, 2].mean()))
    for i in range(1, len(xs)):
        if ys[i - 1] < 0.8 <= ys[i]:
            return xs[i - 1] + (0.8 - ys[i - 1]) * (xs[i] - xs[i - 1]) / (ys[i] - ys[i - 1])
    return float('nan')


def recall_bin(rows, lo, hi):
    m = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
    return float(rows[m, 2].mean())


def metrics(pr, gts):
    t = thr_at_precision(frame_records(pr, gts), 0.9)
    rows = read_flags(pr, gts, conf=t)
    return {'recall_4_5': recall_bin(rows, 4, 5), 'recall_6_8': recall_bin(rows, 6, 8), 'recall_all': float(rows[:, 2].mean()),
            'd80': d80(rows), 'threshold': t}


if __name__ == '__main__':
    gts = load_gts(test_files())
    res = {}
    for q in (640, 960, 1280):
        for k in (0, 1, 2):
            pp, pj, cp, cj = files_for(q, k)
            if not all(os.path.exists(f) for f in (pp, pj, cp, cj)):
                print(q, 'seed', k, 'not evaluated yet'); continue
            plain = pickle.load(open(pp, 'rb'))
            cjs = json.load(open(cj)); beta = float(cjs['beta'])
            two = BC.assemble(pickle.load(open(cp, 'rb')), 20, 0.02, beta)[0]
            r = {'plain': {'mAP': json.load(open(pj))['mAP50_3states'], **metrics(plain, gts)},
                 'cascade': {'mAP': cjs['test']['k20_t0.02']['mAP50_3states'], 'beta': beta, **metrics(two, gts)}}
            res[f"{q}_seed{k}"] = r
            print(q, 'seed', k, 'YOLO11n mAP %.3f  cascade mAP %.3f (beta %.1f)  recall 6-8 px %.2f / %.2f  d80 %.1f / %.1f px' % (
                r['plain']['mAP'], r['cascade']['mAP'], beta, r['plain']['recall_6_8'], r['cascade']['recall_6_8'],
                r['plain']['d80'], r['cascade']['d80']), flush=True)
    summ = {}
    for q in (640, 960, 1280):
        ks = [k for k in (0, 1, 2) if f"{q}_seed{k}" in res]
        if not ks:
            continue
        s = {'seeds': ks}
        for sys_ in ('plain', 'cascade'):
            for m in ('mAP', 'recall_4_5', 'recall_6_8', 'recall_all', 'd80'):
                v = np.array([res[f"{q}_seed{k}"][sys_][m] for k in ks])
                s[f"{sys_}_{m}"] = {'mean': float(v.mean()), 'sd': float(v.std(ddof=1)) if len(v) > 1 else None, 'min': float(v.min()), 'max': float(v.max())}
        g = np.array([res[f"{q}_seed{k}"]['cascade']['mAP'] - res[f"{q}_seed{k}"]['plain']['mAP'] for k in ks])
        s['gain_mAP'] = {'per_seed': g.tolist(), 'mean': float(g.mean()), 'min': float(g.min()), 'max': float(g.max())}
        summ[q] = s
    json.dump({'per_run': res, 'summary': summ}, open(f"{OUT}/seed_summary.json", 'w'), indent=1)
    print('\nmean (sd) over seeds')
    for q, s in summ.items():
        f = lambda key: '%.3f (%s)' % (s[key]['mean'], '%.3f' % s[key]['sd'] if s[key]['sd'] is not None else '-')
        print(q, 'seeds', s['seeds'], '| YOLO11n mAP', f('plain_mAP'), '| cascade mAP', f('cascade_mAP'),
              '| gain per seed', [round(x, 3) for x in s['gain_mAP']['per_seed']],
              '| d80 YOLO11n', f('plain_d80'), 'cascade', f('cascade_d80'))
