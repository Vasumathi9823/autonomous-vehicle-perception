"""AP at IoU 0.5 per lamp size bin (threshold free), plain detector against cascade, on BSTLD (3 runs per width) and BDD100K.

Matching is the paper's (ap_eval.ap_class, Ultralytics v8.4 one-to-one matching at IoU 0.5) done once per frame and state. For a
size bin [lo, hi) of the lamp diameter (shorter box side in pixels of the 1280 x 720 frame), as in the COCO size ranges:
  a detection matched to a light inside the bin is a true positive, a detection matched to a light outside the bin is ignored,
  an unmatched detection is a false positive if its own diameter lies in the bin and is ignored otherwise;
  AP of the bin uses the number of lights inside the bin. The mean is over the three states present (red, green, yellow).
Intervals: BSTLD two level bootstrap (150 frame blocks of the test video, paired, and the three runs drawn with replacement);
BDD100K paired bootstrap of the 1,500 independent test images (paper protocol run: K = 40, results/preds_bdd_test_e100.pkl).
2,000 resamples. No threshold is involved. Test images only, nothing is tuned.
usage: python size_ap.py -> EffDet/results/next/size_ap.json
"""
import glob, json, pickle
import numpy as np
from review_common import R, test_files
from predict_cache import load_gts
from ap_eval import iou_mat, compute_ap
import bstld_cascade as BC
from seed_summary import files_for
from d80_ci import BLOCK, OUT

EMPTY = (np.zeros(0, int), np.zeros(0), np.zeros((0, 4)))
BINS = [(0, 4), (3, 5), (4, 8), (8, 11), (11, 16), (16, 1e9), (0, 1e9)]


def frame_bins(pr, gts, files):
    """per frame, state and bin: (conf array, tp array) with ignored detections removed, and the number of lights in the bin"""
    out = []
    for p in files:
        g = gts[p]; pc, pf, pb = pr.get(p, EMPTY)
        fr = {}
        for c in (0, 1, 2):
            gg = g[g[:, 0] == c] if len(g) else g.reshape(-1, 5)
            gd = np.minimum(gg[:, 3] * 1280, gg[:, 4] * 720) if len(gg) else np.zeros(0)
            sel = np.where(pc == c)[0]; sel = sel[np.argsort(-pf[sel], kind='stable')]
            dd = np.minimum(pb[sel, 2] * 1280, pb[sel, 3] * 720) if len(sel) else np.zeros(0)
            match = np.full(len(sel), -1)
            if len(sel) and len(gg):
                M = iou_mat(gg[:, 1:], pb[sel]); gi, pj = np.where(M >= 0.5)
                if len(gi):
                    o = np.argsort(-M[gi, pj], kind='stable'); gi, pj = gi[o], pj[o]
                    _, u = np.unique(pj, return_index=True); gi, pj = gi[u], pj[u]
                    _, u = np.unique(gi, return_index=True); gi, pj = gi[u], pj[u]
                    match[pj] = gi
            for b, (lo, hi) in enumerate(BINS):
                ing = (gd >= lo) & (gd < hi)
                tp = (match >= 0) & ing[np.clip(match, 0, None)] if len(gg) else np.zeros(len(sel), bool)
                fp = (match < 0) & (dd >= lo) & (dd < hi)
                keep = tp | fp
                fr[(c, b)] = (pf[sel][keep], tp[keep].astype(float), int(ing.sum()))
        out.append(fr)
    return out


def group(fb, groups):
    """sum frames into groups (blocks of frames, or single images)"""
    res = []
    for idx in groups:
        d = {}
        for k in fb[0]:
            d[k] = (np.concatenate([fb[i][k][0] for i in idx]), np.concatenate([fb[i][k][1] for i in idx]), sum(fb[i][k][2] for i in idx))
        res.append(d)
    return res


def bin_map(G, pick):
    """mean AP over the states present, for every bin"""
    out = []
    for b in range(len(BINS)):
        aps = []
        for c in (0, 1, 2):
            n = sum(G[j][(c, b)][2] for j in pick)
            if n == 0:
                continue
            f = np.concatenate([G[j][(c, b)][0] for j in pick]); t = np.concatenate([G[j][(c, b)][1] for j in pick])
            if not len(t):
                aps.append(0.0); continue
            o = np.argsort(-f, kind='stable'); t = t[o]; tpc, fpc = np.cumsum(t), np.cumsum(1 - t)
            aps.append(compute_ap(tpc / n, tpc / np.maximum(tpc + fpc, 1e-12))[0])
        out.append(float(np.mean(aps)) if aps else np.nan)
    return np.array(out)


def lights_per_bin(gts, files):
    d = np.concatenate([np.minimum(gts[p][:, 3] * 1280, gts[p][:, 4] * 720)[gts[p][:, 0] < 3] for p in files if len(gts[p])])
    return {f"{lo:g}-{hi:g}": int(((d >= lo) & (d < hi)).sum()) for lo, hi in BINS}


res = {'bins': [f"{lo:g}-{hi:g}" for lo, hi in BINS]}
rng = np.random.default_rng(0)
fmt = lambda v: '[' + ', '.join('%+.1f' % (100 * x) for x in v) + ']'

# ---------------- BSTLD
files = test_files(); gts = load_gts(files)
nb = int(np.ceil(len(files) / BLOCK)); groups = [list(range(i * BLOCK, min((i + 1) * BLOCK, len(files)))) for i in range(nb)]
res['bstld_lights_per_bin'] = lights_per_bin(gts, files)
print('BSTLD lights per bin', res['bstld_lights_per_bin'], flush=True)
B = [(rng.integers(0, nb, nb), rng.integers(0, 3, 3)) for _ in range(2000)]
allp = np.arange(nb)
for q in (640, 960, 1280):
    G = {'plain': [], 'cascade': []}
    for k in (0, 1, 2):
        pp, pj, cp, cj = files_for(q, k)
        G['plain'].append(group(frame_bins(pickle.load(open(pp, 'rb')), gts, files), groups))
        G['cascade'].append(group(frame_bins(BC.assemble(pickle.load(open(cp, 'rb')), 20, 0.02, float(json.load(open(cj))['beta']))[0], gts, files), groups))
    pt = {s: np.array([bin_map(G[s][k], allp) for k in range(3)]) for s in G}
    bo = []
    for pick, runs in B:
        v = {(s, k): bin_map(G[s][k], pick) for s in G for k in set(runs.tolist())}
        bo.append(np.mean([v[('cascade', k)] - v[('plain', k)] for k in runs], 0))
    bo = np.array(bo)
    d = pt['cascade'].mean(0) - pt['plain'].mean(0)
    ci = np.nanpercentile(bo, [2.5, 97.5], axis=0)
    res[f'bstld_{q}'] = {'plain_per_run': pt['plain'].tolist(), 'cascade_per_run': pt['cascade'].tolist(), 'diff_mean': d.tolist(), 'ci95': ci.T.tolist()}
    print(f'BSTLD {q}: plain mean', fmt(pt['plain'].mean(0)), '| cascade mean', fmt(pt['cascade'].mean(0)), flush=True)
    print('   diff', ' '.join(f"{res['bins'][b]}: {100*d[b]:+.1f} [{100*ci[0, b]:+.1f}, {100*ci[1, b]:+.1f}]" for b in range(len(BINS))), flush=True)

# ---------------- BDD100K (paper protocol run)
tf = sorted(g.replace(chr(92), '/') for g in glob.glob(f"{R}/data/bdd_tl/test/images/*.jpg")); tg = load_gts(tf)
P = pickle.load(open(f"{R}/results/preds_bdd_test_e100.pkl", 'rb'))
res['bdd_lights_per_bin'] = lights_per_bin(tg, tf)
print('BDD100K lights per bin', res['bdd_lights_per_bin'], flush=True)
Gb = {s: group(frame_bins(P[k], tg, tf), [[i] for i in range(len(tf))]) for s, k in (('plain', 'base'), ('cascade', 'cascade'))}
alli = np.arange(len(tf))
pt = {s: bin_map(Gb[s], alli) for s in Gb}
bo = np.array([bin_map(Gb['cascade'], pk) - bin_map(Gb['plain'], pk) for pk in (rng.integers(0, len(tf), len(tf)) for _ in range(2000))])
ci = np.nanpercentile(bo, [2.5, 97.5], axis=0); d = pt['cascade'] - pt['plain']
res['bdd'] = {'plain': pt['plain'].tolist(), 'cascade': pt['cascade'].tolist(), 'diff': d.tolist(), 'ci95': ci.T.tolist(), 'beta': P.get('beta')}
print('BDD100K: plain', fmt(pt['plain']), '| cascade', fmt(pt['cascade']), flush=True)
print('   diff', ' '.join(f"{res['bins'][b]}: {100*d[b]:+.1f} [{100*ci[0, b]:+.1f}, {100*ci[1, b]:+.1f}]" for b in range(len(BINS))), flush=True)
json.dump(res, open(f"{OUT}/size_ap.json", 'w'), indent=1)
