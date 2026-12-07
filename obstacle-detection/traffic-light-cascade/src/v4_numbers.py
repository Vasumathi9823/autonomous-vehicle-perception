"""All numbers that are new or revised in Paper_SMC/main_v4.tex (BSTLD test video and BDD100K test images).

Protocol of version 4
  * Operating threshold: for every system with validation predictions, the score threshold at a pooled precision of 0.9 over the
    three states on the BSTLD validation drives (719 images), applied unchanged to the test video. The test video is used only for
    the final evaluation. Systems: YOLO11n at 640, 960, 1280 (runs 0, 1, 2), the cascade with these first stages (run k = baseline
    run k + second stage run k), YOLO11n with the stride 4 head (P2) at 1280 and the cascade on it (one run each).
  * Lamp size bins, mutually exclusive, lamp diameter = shorter box side in pixels of the 1280 x 720 frame:
    [0, 4), [4, 8), [8, 11), [11, inf), and all lights.
  * Recall at the validation threshold per bin, test precision at that threshold, d80 (seed_summary.d80, bins with >= 40 lights),
    recognition distance Z = f D / d80 with f = 1108.5 px (1280 px, 60 deg field of view) and D = 0.2 m, highest stopping speed from
    Z = v t_r + v^2 / (2 a) with t_r = 1 s and a = 0.5 g (paper eq. zreq and zrec).
  * AP per size bin (threshold free, COCO style: detections matched to lights outside the bin are ignored, unmatched detections are
    false positives only if their own diameter lies in the bin), paper matching (ap_eval). Also for the systems without validation
    predictions (YOLO11s, SAHI, ablation variants, image corruptions).
  * Intervals: 2,000 resamples. Two level (150 frame blocks of the test video, paired, and runs drawn with replacement; a one run
    system has no run term) for pairs with a three run system, frame blocks only for one run systems. Same random draws as
    size_ap.py, valthr_eval3.py and valthr_cross.py (numpy default_rng(0)).
usage: python v4_numbers.py -> EffDet/results/next/v4_numbers.json
"""
import glob, json, pickle
import numpy as np
from review_common import R, test_files, frame_records, OUT as ROUT
from review_matched import thr_at_precision
from predict_cache import load_gts
from ap_eval import iou_mat, compute_ap
import bstld_cascade as BC
from seed_summary import files_for, d80
from d80_ci import per_block, BLOCK, OUT

EMPTY = (np.zeros(0, int), np.zeros(0), np.zeros((0, 4)))
SB = [(0, 4), (4, 8), (8, 11), (11, 1e9), (0, 1e9)]
SBN = ['<4', '4-8', '8-11', '>=11', 'all']
F_PX, D_M, T_R, A = 1280 / (2 * np.tan(np.radians(30))), 0.2, 1.0, 0.5 * 9.81
dist = lambda d: F_PX * D_M / d
vmax = lambda Z: 3.6 * A * (-T_R + np.sqrt(T_R ** 2 + 2 * Z / A))


# ---------------------------------------------------------------- size binned AP
def frame_bins(pr, gts, files):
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
            for b, (lo, hi) in enumerate(SB):
                ing = (gd >= lo) & (gd < hi)
                tp = (match >= 0) & ing[np.clip(match, 0, None)] if len(gg) else np.zeros(len(sel), bool)
                fp = (match < 0) & (dd >= lo) & (dd < hi)
                keep = tp | fp
                fr[(c, b)] = (pf[sel][keep], tp[keep].astype(float), int(ing.sum()))
        out.append(fr)
    return out


def group(fb, groups):
    return [{k: (np.concatenate([fb[i][k][0] for i in idx]), np.concatenate([fb[i][k][1] for i in idx]), sum(fb[i][k][2] for i in idx))
             for k in fb[0]} for idx in groups]


def size_ap(G, pick):
    out = []
    for b in range(len(SB)):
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


# ---------------------------------------------------------------- recall at a fixed threshold
def at_thr(D, pick, thr):
    det, lam = D
    f = np.concatenate([det[i][0] for i in pick]); t = np.concatenate([det[i][1] for i in pick])
    L = np.concatenate([lam[i] for i in pick]); hit = (L[:, 1] >= thr) & (L[:, 1] > 0)
    rec = [float(hit[(L[:, 0] >= lo) & (L[:, 0] < hi)].mean()) for lo, hi in SB]
    return np.array([float(t[f >= thr].mean()) if (f >= thr).any() else np.nan] + rec + [d80(np.stack([L[:, 0], L[:, 0], hit], 1).astype(float))])


VTN = ['test_precision'] + [f'recall_{n}' for n in SBN] + ['d80']

files = test_files(); gts = load_gts(files)
vfiles = sorted(q.replace(chr(92), "/") for q in glob.glob(f"{R}/data/bstld/val/images/*.png")); vgts = load_gts(vfiles)
nb = int(np.ceil(len(files) / BLOCK)); groups = [list(range(i * BLOCK, min((i + 1) * BLOCK, len(files)))) for i in range(nb)]
blocks = [files[i * BLOCK:(i + 1) * BLOCK] for i in range(nb)]; allp = np.arange(nb)
rng = np.random.default_rng(0)
B = [(rng.integers(0, nb, nb), rng.integers(0, 3, 3)) for _ in range(2000)]


def casc_pred(cache_pkl, beta):
    return BC.assemble(pickle.load(open(cache_pkl, 'rb')), 20, 0.02, beta)[0]


def entry(test_pred, val_pred=None):
    e = {'G': group(frame_bins(test_pred, gts, files), groups)}
    if val_pred is not None:
        e['thr'] = thr_at_precision(frame_records(val_pred, vgts), 0.9)
        e['D'] = per_block(test_pred, gts, files, blocks)
    return e


S = {}
for q in (640, 960, 1280):
    S[f'plain{q}'], S[f'casc{q}'] = [], []
    for k in (0, 1, 2):
        pp, pj, cp, cj = files_for(q, k); vs = '' if k == 0 else f'_seed{k}'
        beta = float(json.load(open(cj))['beta'])
        S[f'plain{q}'].append(entry(pickle.load(open(pp, 'rb')), pickle.load(open(f"{R}/results/bstld_n{q}{vs}_val.pkl", 'rb'))))
        S[f'casc{q}'].append(entry(casc_pred(cp, beta), casc_pred(f"{R}/results/bstld_s2cache_s16_n{q}{vs}_val.pkl", beta)))
    print('loaded', q, flush=True)
bp2 = float(json.load(open(f"{R}/EffDet/results/bstld_cascade_s16_p2_1280.json"))['beta'])
S['p2'] = [entry(pickle.load(open(f"{R}/results/bstld_p2_1280_test.pkl", 'rb')), pickle.load(open(f"{R}/results/bstld_p2_1280_val.pkl", 'rb')))]
S['p2casc'] = [entry(casc_pred(f"{R}/results/bstld_s2cache_s16_p2_1280_test.pkl", bp2), casc_pred(f"{R}/results/bstld_s2cache_s16_p2_1280_val.pkl", bp2))]
# systems with test predictions only (size binned AP)
T = {'yolo11s960': pickle.load(open(f"{R}/results/bstld_s960_test.pkl", 'rb')),
     'casc_yolo11s960': pickle.load(open(f"{ROUT}/cascade_s960.pkl", 'rb')),
     'sahi640': pickle.load(open(f"{ROUT}/sahi_n640.pkl", 'rb')),
     'abl_full_upsampled': pickle.load(open(f"{ROUT}/ablation_bstld_s2s16_native.pkl", 'rb')),
     'abl_down640_upsampled': pickle.load(open(f"{ROUT}/ablation_bstld_s2s16_reduced640.pkl", 'rb')),
     'abl_full_not_upsampled_s2m1': pickle.load(open(f"{ROUT}/ablation_bstld_s2m1_nomag.pkl", 'rb')),
     'abl_ground_truth_crops': pickle.load(open(f"{ROUT}/ablation_bstld_s2s16_oracle.pkl", 'rb')),
     'casc960_N5': pickle.load(open(f"{ROUT}/temporal_bstld_n960_N5.pkl", 'rb'))['preds'],
     'casc1280_N5': pickle.load(open(f"{ROUT}/temporal_bstld_n1280_N5.pkl", 'rb'))['preds']}
for n, pr in T.items():
    S[n] = [entry(pr)]
print('loaded all', flush=True)

res = {'protocol': __doc__, 'size_bins': SBN, 'valthr_names': VTN, 'camera': {'f_px': F_PX, 'D_m': D_M, 't_r_s': T_R, 'a_mps2': A},
       'lights_per_bin': {}}
d = np.concatenate([np.minimum(gts[p][:, 3] * 1280, gts[p][:, 4] * 720)[gts[p][:, 0] < 3] for p in files if len(gts[p])])
res['lights_per_bin'] = {n: int(((d >= lo) & (d < hi)).sum()) for n, (lo, hi) in zip(SBN, SB)}

# point values
res['point'] = {}
for s, v in S.items():
    r = {'size_ap_per_run': [size_ap(e['G'], allp).tolist() for e in v]}
    if 'thr' in v[0]:
        pv = [at_thr(e['D'], allp, e['thr']) for e in v]
        r.update({'val_threshold_per_run': [e['thr'] for e in v], 'valthr_per_run': [x.tolist() for x in pv],
                  'distance_m_per_run': [dist(x[-1]) for x in pv], 'vmax_kmh_per_run': [vmax(dist(x[-1])) for x in pv],
                  'distance_m_of_mean_d80': dist(np.mean([x[-1] for x in pv])), 'vmax_kmh_of_mean_d80': vmax(dist(np.mean([x[-1] for x in pv])))})
    res['point'][s] = r
    print(s, 'AP bins', np.round(np.mean(r['size_ap_per_run'], 0), 3).tolist(),
          ('| valthr ' + str(np.round(np.mean(r['valthr_per_run'], 0), 3).tolist())) if 'valthr_per_run' in r else '', flush=True)

# bootstrap draws for all systems (runs drawn for three run systems, run 0 for the others)
BA = {s: np.full((len(B), len(v), len(SB)), np.nan) for s, v in S.items()}
BV = {s: np.full((len(B), len(v), len(VTN)), np.nan) for s, v in S.items() if 'thr' in v[0]}
for b, (pick, runs) in enumerate(B):
    for s, v in S.items():
        for k in (set(runs.tolist()) | {0} if len(v) == 3 else {0}):
            BA[s][b, k] = size_ap(v[k]['G'], pick)
            if s in BV:
                BV[s][b, k] = at_thr(v[k]['D'], pick, v[k]['thr'])
    if b % 250 == 0:
        print('resample', b, flush=True)


def agg(arr, s, b, two_level=True):
    v = arr[s][b]
    return v[B[b][1]].mean(0) if (v.shape[0] == 3 and two_level) else v[0]


def ptm(s, key):
    return np.mean(res['point'][s][key], 0)


def compare(A_, B_, two_level=True):
    out = {}
    # size AP
    if two_level:
        pa, pb = ptm(A_, 'size_ap_per_run'), ptm(B_, 'size_ap_per_run')
    else:
        pa, pb = np.array(res['point'][A_]['size_ap_per_run'][0]), np.array(res['point'][B_]['size_ap_per_run'][0])
    bo = np.array([agg(BA, A_, b, two_level) - agg(BA, B_, b, two_level) for b in range(len(B))])
    ci = np.nanpercentile(bo, [2.5, 97.5], axis=0)
    out['size_ap_diff'] = {n: [float(pa[i] - pb[i]), float(ci[0, i]), float(ci[1, i])] for i, n in enumerate(SBN)}
    if A_ in BV and B_ in BV:
        if two_level:
            va, vb = ptm(A_, 'valthr_per_run'), ptm(B_, 'valthr_per_run')
        else:
            va, vb = np.array(res['point'][A_]['valthr_per_run'][0]), np.array(res['point'][B_]['valthr_per_run'][0])
        bo = []
        for b in range(len(B)):
            xa, xb = agg(BV, A_, b, two_level), agg(BV, B_, b, two_level)
            bo.append(np.concatenate([xa[:-1] - xb[:-1], [xb[-1] / xa[-1] - 1]]))
        bo = np.array(bo); ci = np.nanpercentile(bo, [2.5, 97.5], axis=0)
        pt = np.concatenate([va[:-1] - vb[:-1], [vb[-1] / va[-1] - 1]])
        names = VTN[:-1] + ['distance_gain']
        out['valthr_diff'] = {n: [float(pt[i]), float(ci[0, i]), float(ci[1, i])] for i, n in enumerate(names)}
    return out


pairs = [('casc640', 'plain640'), ('casc960', 'plain960'), ('casc1280', 'plain1280'), ('casc960', 'plain1280'), ('casc640', 'plain1280'),
         ('p2', 'plain1280'), ('casc1280', 'p2'), ('casc960', 'p2'), ('p2casc', 'p2'), ('p2casc', 'casc1280')]
res['compare_two_level'] = {}
for A_, B_ in pairs:
    r = compare(A_, B_)
    res['compare_two_level'][f'{A_} - {B_}'] = r
    print(f'{A_} - {B_}', 'AP', {n: [round(100 * x, 1) for x in v] for n, v in r['size_ap_diff'].items()}, flush=True)
    if 'valthr_diff' in r:
        print('    valthr', {n: [round(100 * x, 1) for x in v] for n, v in r['valthr_diff'].items()}, flush=True)
# one run comparisons (run 0 of three run systems, frame blocks only)
pairs1 = [('yolo11s960', 'casc960'), ('casc_yolo11s960', 'yolo11s960'), ('sahi640', 'casc640'), ('sahi640', 'plain1280'),
          ('casc960_N5', 'casc960'), ('casc1280_N5', 'casc1280'), ('casc960_N5', 'plain1280')]
res['compare_run0_frames_only'] = {}
for A_, B_ in pairs1:
    r = compare(A_, B_, two_level=False)
    res['compare_run0_frames_only'][f'{A_} - {B_}'] = r
    print(f'{A_} - {B_} (run 0)', 'AP', {n: [round(100 * x, 1) for x in v] for n, v in r['size_ap_diff'].items()}, flush=True)

# image corruptions: every second frame, plain1280 run 0 and cascade 1280 run 0, AP per size bin (point values)
f2 = test_files(step=2); g2 = load_gts(f2)
res['corruptions'] = {}
for cond in ('clean', 'blur5', 'blur9', 'noise8', 'noise16', 'dark05', 'bright16', 'jpeg30', 'jpeg15'):
    dd = pickle.load(open(f"{ROUT}/degrade_{cond}.pkl", 'rb'))
    r = {k: size_ap(group(frame_bins(dd[k], g2, f2), [list(range(len(f2)))]), [0]).tolist() for k in ('plain', 'two')}
    res['corruptions'][cond] = r
    print('corruption', cond, {k: [round(x, 3) for x in v] for k, v in r.items()}, flush=True)

# BDD100K, paper run (K = 40, crops 2 copies per light and 1 background crop per training image), AP per size bin
tf = sorted(g.replace(chr(92), '/') for g in glob.glob(f"{R}/data/bdd_tl/test/images/*.jpg")); tg = load_gts(tf)
P = pickle.load(open(f"{R}/results/preds_bdd_test_e100.pkl", 'rb'))
Gb = {s: group(frame_bins(P[k], tg, tf), [[i] for i in range(len(tf))]) for s, k in (('plain', 'base'), ('cascade', 'cascade'))}
alli = np.arange(len(tf)); rb = np.random.default_rng(0)
pt = {s: size_ap(Gb[s], alli) for s in Gb}
bo = np.array([size_ap(Gb['cascade'], pk) - size_ap(Gb['plain'], pk) for pk in (rb.integers(0, len(tf), len(tf)) for _ in range(2000))])
ci = np.nanpercentile(bo, [2.5, 97.5], axis=0)
db = np.concatenate([np.minimum(tg[p][:, 3] * 1280, tg[p][:, 4] * 720) for p in tf if len(tg[p])])
res['bdd'] = {'lights_per_bin': {n: int(((db >= lo) & (db < hi)).sum()) for n, (lo, hi) in zip(SBN, SB)},
              'plain': pt['plain'].tolist(), 'cascade': pt['cascade'].tolist(),
              'diff': {n: [float(pt['cascade'][i] - pt['plain'][i]), float(ci[0, i]), float(ci[1, i])] for i, n in enumerate(SBN)},
              'beta': P.get('beta')}
print('BDD100K', res['bdd'], flush=True)
json.dump(res, open(f"{OUT}/v4_numbers.json", 'w'), indent=1, default=float)
print('done', flush=True)
