"""Confidence interval for the gain in recognition distance that covers both the test frames and the training runs.

For each input width q and training run k (seeds 0, 1, 2), the baseline and the cascade are evaluated as in the paper: the threshold
is set at a pooled precision of 0.9 on the (resampled) test frames, and d80 is the lamp diameter at a recall of 0.8 (linear
interpolation between the mean diameters of the bins with at least 40 lights, seed_summary.d80). The distance gain is
mean d80 of the baseline / mean d80 of the cascade - 1 (distance is inversely proportional to the lamp diameter).

Two level bootstrap, 2,000 resamples:
  frames  blocks of 150 consecutive frames of the test video drawn with replacement (as in review_stats.boot), the same blocks
          for both systems and all runs (paired);
  runs    three training runs drawn with replacement from the three runs; the baseline and the cascade of a run stay together.
'frames only' keeps all three runs in every resample. Test frames only, nothing is tuned.
usage: python d80_ci.py      -> EffDet/results/next/d80_ci.json
"""
import os, json, pickle
import numpy as np
from review_common import R, test_files, frame_records, EMPTY
from review_matched import thr_at_precision
from predict_cache import load_gts
from ap_eval import iou_mat
import bstld_cascade as BC
from seed_summary import files_for, d80

OUT = f"{R}/EffDet/results/next"
BLOCK, NB_RES = 150, 2000


def light_maxconf(pr, gts, files):
    """per frame: array of (lamp diameter, highest confidence of a right class detection with IoU >= 0.5, 0 if none)"""
    out = {}
    for p in files:
        g = gts[p]
        pc, pf, pb = pr.get(p, EMPTY)
        rows = []
        for x in g:
            c = int(x[0])
            if c == 3:
                continue
            lamp = min(x[3] * 1280, x[4] * 720)
            sel = np.where(pc == c)[0]
            m = 0.0
            if len(sel):
                io = iou_mat(x[None, 1:], pb[sel])[0]
                ok = io >= 0.5
                if ok.any():
                    m = float(pf[sel][ok].max())
            rows.append((lamp, m))
        out[p] = np.array(rows, float).reshape(-1, 2)
    return out


def per_block(pr, gts, files, blocks):
    rec = frame_records(pr, gts)
    det, lam = [], []
    for bl in blocks:
        f = np.concatenate([rec[p][c][0] for p in bl for c in (0, 1, 2)])
        t = np.concatenate([rec[p][c][1] for p in bl for c in (0, 1, 2)]).astype(float)
        det.append((f, t))
    lm = light_maxconf(pr, gts, files)
    for bl in blocks:
        lam.append(np.concatenate([lm[p] for p in bl]))
    return det, lam


def thr_from(det_list, P=0.9):
    f = np.concatenate([d[0] for d in det_list]); t = np.concatenate([d[1] for d in det_list])
    o = np.argsort(-f, kind='stable'); f, t = f[o], t[o]
    prec = np.cumsum(t) / np.arange(1, len(t) + 1)
    ok = np.where(prec >= P)[0]
    return float(f[ok.max()]) if len(ok) else 1.0


def d80_from(det, lam, pick):
    thr = thr_from([det[i] for i in pick])
    L = np.concatenate([lam[i] for i in pick])
    rows = np.stack([L[:, 0], L[:, 0], (L[:, 1] >= thr) & (L[:, 1] > 0)], 1).astype(float)
    return d80(rows)


if __name__ == '__main__':
    files = test_files()
    gts = load_gts(files)
    nb = int(np.ceil(len(files) / BLOCK))
    blocks = [files[i * BLOCK:(i + 1) * BLOCK] for i in range(nb)]
    allpick = np.arange(nb)
    res = {}
    for q in (640, 960, 1280):
        data = []
        for k in (0, 1, 2):
            pp, pj, cp, cj = files_for(q, k)
            beta = float(json.load(open(cj))['beta'])
            plain = pickle.load(open(pp, 'rb'))
            casc = BC.assemble(pickle.load(open(cp, 'rb')), 20, 0.02, beta)[0]
            data.append({s: per_block(pr, gts, files, blocks) for s, pr in (('plain', plain), ('cascade', casc))})
        point = [(d80_from(*d['plain'], allpick), d80_from(*d['cascade'], allpick)) for d in data]
        mp, mc = np.mean([a for a, _ in point]), np.mean([b for _, b in point])
        rng = np.random.default_rng(0)
        g_two, g_frames = [], []
        for b in range(NB_RES):
            pick = rng.integers(0, nb, nb)
            dd = [(d80_from(*d['plain'], pick), d80_from(*d['cascade'], pick)) for d in data]
            runs = rng.integers(0, 3, 3)
            g_frames.append(np.mean([a for a, _ in dd]) / np.mean([c for _, c in dd]) - 1)
            g_two.append(np.mean([dd[r][0] for r in runs]) / np.mean([dd[r][1] for r in runs]) - 1)
        g_two, g_frames = np.array(g_two), np.array(g_frames)
        ci = lambda g: [float(np.nanpercentile(g, 2.5)), float(np.nanpercentile(g, 97.5))]
        res[str(q)] = {'d80_per_run': point, 'mean_d80_plain': float(mp), 'mean_d80_cascade': float(mc),
                       'gain_point': float(mp / mc - 1), 'ci95_frames_and_runs': ci(g_two), 'ci95_frames_only': ci(g_frames),
                       'share_gain_le_0_frames_and_runs': float(np.nanmean(g_two <= 0)), 'nan_resamples': int(np.isnan(g_two).sum())}
        print(q, 'd80 per run', [(round(a, 2), round(c, 2)) for a, c in point], '| gain %.1f%%' % (100 * (mp / mc - 1)),
              '| CI frames and runs [%.1f, %.1f]%%' % tuple(100 * np.array(ci(g_two))),
              '| CI frames only [%.1f, %.1f]%%' % tuple(100 * np.array(ci(g_frames))),
              '| P(gain<=0) %.3f' % np.nanmean(g_two <= 0), '| nan', int(np.isnan(g_two).sum()), flush=True)
    json.dump(res, open(f"{OUT}/d80_ci.json", 'w'), indent=1)
