"""Pooled out-of-fold evaluation of every system with a cluster (source-group) bootstrap.

Every test frame of the corrected DEFT-v2 data appears in exactly one test fold, so concatenating the five test folds gives one
out-of-fold prediction per frame.  Frames are resampled by source group (project + 20-frame temporal block, the same unit that
was used to build the folds) because neighbouring frames are almost identical and must not be treated as independent.

Systems are the five LED-level systems and 'full' versions (stage-1 detections for all non-LED classes + the system's LED
detections), so that mAP and housing AP are comparable.  Outputs results/pooled_eval.json and prints a summary.
usage: python pooled_eval.py
"""
import os, sys, re, json, pickle, collections
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from ap_eval import iou_mat
from ultralytics.utils.metrics import compute_ap
from predict_cache import load_gts

R = r"<PROJECT_ROOT>\Revision_2026"
D = R + r"\data\deft_v2"
LED = (5, 6, 7)
NAMES = ['3way', '4way', 'stop', 'pedx', 'car', 'red', 'green', 'yellow', 'slow', 'tlight']
SYSTEMS = ['base', 'p2', 'bddinit', 'res960', 'cascade', 'bddcascade']
PAT = re.compile(r'^(deft-hd-images|deft-object-detection|detf-traffic-sign-detection)_left_image_(\d+)_png\.rf\.')
PATQ = re.compile(r'^qcar_class_training_frame_(\d+)_')


def group_of(path):
    fn = os.path.basename(path)
    m = PAT.match(fn)
    if m:
        return (m.group(1), int(m.group(2)) // 20)
    m = PATQ.match(fn)
    return ('qcar', int(m.group(1)) // 20) if m else ('other', fn)


def load_system(sysname, files_by_fold):
    """merged predictions {image: (cls, conf, xywhn)} over all folds. LED-only cascades are completed with stage-1 non-LED boxes."""
    out = {}
    for t in range(5):
        tag = {'cascade': 'v2cascade', 'bddcascade': 'v2bddcascade'}.get(sysname, 'v2' + sysname)
        p = pickle.load(open(f"{R}/results/preds_{tag}_f{t}.pkl", 'rb'))
        if sysname in ('cascade', 'bddcascade'):
            s1 = pickle.load(open(f"{R}/results/preds_v2{'base' if sysname == 'cascade' else 'bddinit'}_f{t}.pkl", 'rb'))
            for img, (c, f, b) in p.items():
                c1, f1, b1 = s1[img]
                k = ~np.isin(c1, LED)
                out[img] = (np.concatenate([c1[k], c]), np.concatenate([f1[k], f]), np.concatenate([b1[k], b]) if len(b) or k.any() else b1[k])
        else:
            out.update(p)
    return out


def match_records(preds, gts, files, cls, thr):
    """per-image Ultralytics-style matching for one class and IoU threshold.  Returns n_gt[i], det_img, det_conf, det_tp."""
    ngt = np.zeros(len(files), int)
    di, dc, dt = [], [], []
    for i, img in enumerate(files):
        g = gts[img]; g = g[g[:, 0] == cls] if len(g) else g
        ngt[i] = len(g)
        pc, pf, pb = preds[img]
        sel = np.where(pc == cls)[0]
        if len(sel) == 0:
            continue
        sel = sel[np.argsort(-pf[sel], kind='stable')]
        tp = np.zeros(len(sel), bool)
        if len(g):
            M = iou_mat(g[:, 1:], pb[sel])
            gi, pj = np.where(M >= thr)
            if len(gi):
                # same rule as ultralytics engine/validator.py match_predictions (v8.4)
                o = np.argsort(-M[gi, pj], kind='stable'); gi, pj = gi[o], pj[o]
                _, u = np.unique(pj, return_index=True); gi, pj = gi[u], pj[u]
                _, u = np.unique(gi, return_index=True); gi, pj = gi[u], pj[u]
                tp[pj] = True
        di += [i] * len(sel); dc += list(pf[sel]); dt += list(tp)   # sel is confidence-sorted
    di, dc, dt = np.array(di, int), np.array(dc, float), np.array(dt, bool)
    o = np.argsort(-dc, kind='stable')
    return ngt, di[o], dc[o], dt[o]


def weighted_ap(rec, w):
    ngt, di, dc, dt = rec
    n = (w * ngt).sum()
    if n <= 0:
        return np.nan
    if len(di) == 0:
        return 0.0
    ww = w[di]
    tp = np.cumsum(ww * dt); fp = np.cumsum(ww * (~dt))
    ap, _, _ = compute_ap(tp / n, tp / np.maximum(tp + fp, 1e-12))
    return float(ap)


def main(B=2000, seed=0):
    files = []
    for t in range(5):
        files += [l.strip() for l in open(f"{D}/splits/fold{t}_test.txt") if l.strip()]
    gts = load_gts(files)
    fold_of = {}
    for t in range(5):
        for l in open(f"{D}/splits/fold{t}_test.txt"):
            if l.strip():
                fold_of[l.strip()] = t
    grp = [group_of(f) for f in files]
    gid = {g: k for k, g in enumerate(sorted(set(grp), key=str))}
    gi = np.array([gid[g] for g in grp])
    G = len(gid)
    print('frames', len(files), 'groups', G)

    recs = {}
    classes = list(range(10))
    systems = [s for s in SYSTEMS if all(os.path.exists(f"{R}/results/preds_{ {'cascade':'v2cascade','bddcascade':'v2bddcascade'}.get(s,'v2'+s)}_f{t}.pkl") for t in range(5))]
    print('systems', systems)
    for s in systems:
        preds = load_system(s, files)
        recs[s] = {c: {thr: match_records(preds, gts, files, c, thr) for thr in (0.5, 0.75)} for c in classes}
        # AP50-95 needs 10 thresholds for the LED classes only
        for c in LED:
            for thr in np.arange(0.5, 0.96, 0.05):
                k = round(float(thr), 2)
                if k not in recs[s][c]:
                    recs[s][c][k] = match_records(preds, gts, files, c, thr)
        print('matched', s, flush=True)

    ones = np.ones(len(files))

    def led50(s, w):
        return float(np.nanmean([weighted_ap(recs[s][c][0.5], w) for c in LED]))

    def led5095(s, w):
        return float(np.nanmean([np.nanmean([weighted_ap(recs[s][c][round(float(t), 2)], w) for t in np.arange(0.5, 0.96, 0.05)]) for c in LED]))

    out = {'frames': len(files), 'groups': G, 'systems': systems, 'pooled': {}, 'per_fold': {}, 'bootstrap': {}}
    foldmask = {t: np.array([fold_of[f] == t for f in files], float) for t in range(5)}
    for s in systems:
        d = {'mAP50_all10': float(np.nanmean([weighted_ap(recs[s][c][0.5], ones) for c in classes]))}
        for c in classes:
            d[f'AP50_{NAMES[c]}'] = weighted_ap(recs[s][c][0.5], ones)
        d['LED_AP50'] = led50(s, ones); d['LED_AP50_95'] = led5095(s, ones)
        for c in LED:
            d[f'AP50_95_{NAMES[c]}'] = float(np.nanmean([weighted_ap(recs[s][c][round(float(t), 2)], ones) for t in np.arange(0.5, 0.96, 0.05)]))
        out['pooled'][s] = d
        out['per_fold'][s] = {t: {'LED_AP50': led50(s, foldmask[t]),
                                  **{f'AP50_{NAMES[c]}': weighted_ap(recs[s][c][0.5], foldmask[t]) for c in LED}} for t in range(5)}
    # ---- cluster bootstrap ---------------------------------------------------------------------------------------
    rng = np.random.default_rng(seed)
    metrics = {}
    for s in systems:
        metrics[s] = {k: [] for k in ('LED', 'red', 'green', 'yellow', 'tlight', 'mAP50', 'LED95')}
    for b in range(B):
        draw = rng.integers(0, G, G)
        cnt = np.bincount(draw, minlength=G).astype(float)
        w = cnt[gi]
        for s in systems:
            ap = {c: weighted_ap(recs[s][c][0.5], w) for c in classes}
            metrics[s]['LED'].append(np.nanmean([ap[c] for c in LED]))
            metrics[s]['red'].append(ap[5]); metrics[s]['green'].append(ap[6]); metrics[s]['yellow'].append(ap[7])
            metrics[s]['tlight'].append(ap[9]); metrics[s]['mAP50'].append(np.nanmean(list(ap.values())))
            if b < 400:
                metrics[s]['LED95'].append(led5095(s, w))
    ci = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]
    for s in systems:
        out['bootstrap'][s] = {k: {'mean': float(np.nanmean(v)), 'ci95': ci(v)} for k, v in metrics[s].items() if len(v)}
    pairs = [(a, b) for a in systems for b in systems if a != b and systems.index(a) > systems.index(b)]
    out['paired'] = {}
    for a, b in pairs:
        r = {}
        for k in ('LED', 'red', 'green', 'yellow', 'tlight', 'mAP50'):
            dlt = np.array(metrics[a][k]) - np.array(metrics[b][k])
            r[k] = {'diff': float(np.nanmean(dlt)), 'ci95': ci(dlt), 'frac_boot_positive': float(np.nanmean(dlt > 0))}
        out['paired'][f'{a}-{b}'] = r
    json.dump(out, open(f"{R}/results/pooled_eval.json", 'w'), indent=1)
    print('\nPOOLED out-of-fold (all 5 test folds), bootstrap over %d source groups, %d resamples' % (G, B))
    for s in systems:
        p = out['pooled'][s]; bs = out['bootstrap'][s]
        print(f"{s:11s} mAP50 {p['mAP50_all10']:.3f} | LED AP50 {p['LED_AP50']:.3f} {bs['LED']['ci95']} | red {p['AP50_red']:.3f} green {p['AP50_green']:.3f} yellow {p['AP50_yellow']:.3f} tlight {p['AP50_tlight']:.3f} | LED AP50-95 {p['LED_AP50_95']:.3f}")
    for k, v in out['paired'].items():
        if k.split('-')[1] == 'base' or k in ('cascade-bddinit', 'cascade-res960', 'bddcascade-bddinit', 'bddcascade-cascade', 'bddcascade-res960'):
            print(f"{k:22s} LED diff {v['LED']['diff']:+.3f} CI {v['LED']['ci95'][0]:+.3f},{v['LED']['ci95'][1]:+.3f} | green diff {v['green']['diff']:+.3f} CI {v['green']['ci95'][0]:+.3f},{v['green']['ci95'][1]:+.3f}")


if __name__ == '__main__':
    main()
