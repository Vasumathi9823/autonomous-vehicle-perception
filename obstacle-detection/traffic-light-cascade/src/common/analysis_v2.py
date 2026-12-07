"""Analyses on pooled out-of-fold predictions of the corrected DEFT-v2 data (CPU only).
  (a) recall, found-but-low-confidence share and localisation error by LED size (size in 640-px-equivalent sqrt-area)
  (b) confidence distribution of correct LED detections and operating-point recall per class (replaces the old Table III)
  (c) LED AP50 by frame brightness tercile (data-driven replacement of the 'illumination condition' table)
Writes results/analysis_v2.json
"""
import os, sys, json, pickle
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(__file__))
import pooled_eval as P
from ap_eval import iou_mat

R = P.R
LED = (5, 6, 7)
NAMES = {5: 'red', 6: 'green', 7: 'yellow'}


def main():
    files = []
    for t in range(5):
        files += [l.strip() for l in open(f"{P.D}/splits/fold{t}_test.txt") if l.strip()]
    gts = P.load_gts(files)
    systems = [s for s in ('base', 'bddinit', 'res960', 'cascade', 'bddcascade') if
               all(os.path.exists(f"{R}/results/preds_{ {'cascade':'v2cascade','bddcascade':'v2bddcascade'}.get(s,'v2'+s)}_f{t}.pkl") for t in range(5))]
    preds = {s: P.load_system(s, files) for s in systems}
    out = {'systems': systems}

    # ---- (a) by size -------------------------------------------------------------------------------------------------
    edges = [0, 7, 9, 12, 20, 1e9]
    labs = ['<7', '7-9', '9-12', '12-20', '>=20']
    from PIL import Image
    SZ = {f: Image.open(f).size for f in files}          # actual (W, H) of every frame: 370 frames are 1920x1080, 1146 are 640x640
    rows = []
    for img in files:
        g = gts[img]; Wi, Hi = SZ[img]; sc = 640.0 / max(Wi, Hi)
        for x in g:
            if int(x[0]) in LED:
                rows.append((img, int(x[0]), x[1:], np.sqrt(x[3] * Wi * sc * x[4] * Hi * sc), Wi, Hi))   # size at the 640-px detector input
    sizes = np.array([r[3] for r in rows])
    out['size_bins'] = labs
    out['size_counts'] = [int(((sizes >= edges[i]) & (sizes < edges[i + 1])).sum()) for i in range(5)]
    tau = 0.25
    for s in systems:
        found, found_any, err_abs, err_rel = [], [], [], []
        for img, c, box, sz, Wi, Hi in rows:
            pc, pf, pb = preds[s][img]
            k = np.where(pc == c)[0]
            ok = ok_any = False
            if len(k):
                iou = iou_mat(box[None], pb[k])[0]
                ok_any = (iou >= 0.5).any()
                kk = k[pf[k] >= tau]
                if len(kk):
                    ii = iou_mat(box[None], pb[kk])[0]
                    ok = (ii >= 0.5).any()
                    j = np.argmax(ii)
                    if ii[j] >= 0.3:
                        sc = 640.0 / max(Wi, Hi)
                        d = np.hypot((pb[kk][j, 0] - box[0]) * Wi * sc, (pb[kk][j, 1] - box[1]) * Hi * sc)   # centre error in input pixels
                        err_abs.append((sz, d)); err_rel.append((sz, d / sz))
            found.append(ok); found_any.append(ok_any)
        found, found_any = np.array(found), np.array(found_any)
        res = {'recall_conf0.25': [], 'recall_any_conf': []}
        for i in range(5):
            m = (sizes >= edges[i]) & (sizes < edges[i + 1])
            res['recall_conf0.25'].append(float(found[m].mean()) if m.any() else None)
            res['recall_any_conf'].append(float(found_any[m].mean()) if m.any() else None)
        ea = np.array(err_abs); er = np.array(err_rel)
        if len(ea):
            res['median_center_error_px_input'] = [float(np.median(ea[(ea[:, 0] >= edges[i]) & (ea[:, 0] < edges[i + 1]), 1])) if ((ea[:, 0] >= edges[i]) & (ea[:, 0] < edges[i + 1])).any() else None for i in range(5)]
            res['median_rel_error'] = [float(np.median(er[(er[:, 0] >= edges[i]) & (er[:, 0] < edges[i + 1]), 1])) if ((er[:, 0] >= edges[i]) & (er[:, 0] < edges[i + 1])).any() else None for i in range(5)]
            res['n_matched'] = [int(((ea[:, 0] >= edges[i]) & (ea[:, 0] < edges[i + 1])).sum()) for i in range(5)]
            res['loglog_slope_abs_err_vs_size'] = float(np.polyfit(np.log(ea[:, 0]), np.log(np.maximum(ea[:, 1], 0.05)), 1)[0])
        out.setdefault('by_size', {})[s] = res

    # ---- (b) confidence of correct detections -------------------------------------------------------------------------
    out['confidence'] = {}
    for s in ('base', 'cascade'):
        if s not in preds:
            continue
        d = {}
        for c in LED:
            confs, n_gt, rec = [], 0, {0.001: 0, 0.25: 0, 0.5: 0}
            for img in files:
                g = gts[img]; g = g[g[:, 0] == c]
                pc, pf, pb = preds[s][img]
                k = np.where(pc == c)[0]
                for x in g:
                    n_gt += 1
                    if len(k):
                        iou = iou_mat(x[None, 1:], pb[k])[0]
                        m = iou >= 0.5
                        if m.any():
                            top = pf[k][m].max(); confs.append(top)
                            for th in rec:
                                rec[th] += int(top >= th)
            confs = np.array(confs)
            d[NAMES[c]] = {'n_gt': n_gt, 'found_any': len(confs), 'recall_any': len(confs) / n_gt,
                           'recall@0.25': rec[0.25] / n_gt, 'recall@0.5': rec[0.5] / n_gt,
                           'conf_p25_median_p75': [float(np.percentile(confs, q)) for q in (25, 50, 75)] if len(confs) else None}
        out['confidence'][s] = d

    # ---- (c) brightness terciles --------------------------------------------------------------------------------------
    lum = np.array([cv2.cvtColor(cv2.resize(cv2.imread(f), (480, 270)), cv2.COLOR_BGR2GRAY).mean() for f in files])
    q = np.quantile(lum, [1 / 3, 2 / 3])
    terc = np.digitize(lum, q)
    out['brightness_terciles'] = {'edges_mean_gray': [float(x) for x in q], 'n_frames': [int((terc == i).sum()) for i in range(3)]}
    recs = {s: {c: P.match_records(preds[s], gts, files, c, 0.5) for c in LED} for s in systems}
    out['led_ap50_by_tercile'] = {}
    for s in systems:
        out['led_ap50_by_tercile'][s] = [float(np.nanmean([P.weighted_ap(recs[s][c], (terc == i).astype(float)) for c in LED])) for i in range(3)]
        out.setdefault('led_ap50_by_tercile_perclass', {})[s] = [{NAMES[c]: P.weighted_ap(recs[s][c], (terc == i).astype(float)) for c in LED} for i in range(3)]
    # ---- (d) by source resolution: native 1920x1080 frames vs 640x640 exports -----------------------------------------
    hd = np.array([SZ[f][0] == 1920 for f in files]).astype(float)
    out['resolution_subsets'] = {'n_frames_hd': int(hd.sum()), 'n_frames_640': int((1 - hd).sum()),
                                 'n_led_hd': int(sum(1 for r in rows if r[4] == 1920)), 'n_led_640': int(sum(1 for r in rows if r[4] != 1920)),
                                 'median_led_size_hd': float(np.median([r[3] for r in rows if r[4] == 1920])),
                                 'median_led_size_640': float(np.median([r[3] for r in rows if r[4] != 1920]))}
    out['led_ap50_by_resolution_subset'] = {s: {'hd': float(np.nanmean([P.weighted_ap(recs[s][c], hd) for c in LED])),
                                                 '640': float(np.nanmean([P.weighted_ap(recs[s][c], 1 - hd) for c in LED]))} for s in systems}
    print(out['resolution_subsets']); print(out['led_ap50_by_resolution_subset'])
    json.dump(out, open(f"{R}/results/analysis_v2.json", 'w'), indent=1)
    print(json.dumps({k: out[k] for k in ('size_counts', 'brightness_terciles', 'led_ap50_by_tercile')}, indent=1))
    for s, v in out['by_size'].items():
        print(s, 'recall@0.25', [None if x is None else round(x, 2) for x in v['recall_conf0.25']], 'any', [None if x is None else round(x, 2) for x in v['recall_any_conf']])
    for s, v in out['confidence'].items():
        print(s, {k: (round(x['recall_any'], 2), round(x['recall@0.25'], 2), x['conf_p25_median_p75'] and [round(y, 2) for y in x['conf_p25_median_p75']]) for k, x in v.items()})


if __name__ == '__main__':
    main()
