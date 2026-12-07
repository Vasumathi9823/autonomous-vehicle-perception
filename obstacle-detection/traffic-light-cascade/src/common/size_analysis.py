"""Localisation / detection behaviour as a function of object size (empirical test of the 'scale-independent absolute
annotation error' assumption behind the CIoU analysis).  For each ground-truth state box we take the best same-class
detection (IoU > 0.1) and record: detected (IoU>=0.5 & conf>=CONF), IoU, absolute centre error (original pixels),
relative centre error (= error / sqrt-area).  Aggregated by object size (sqrt-area in ORIGINAL pixels).
usage: python size_analysis.py deft  |  python size_analysis.py bdd WEIGHTS"""
import os, sys, json, pickle, glob
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from predict_cache import predict_list, load_gts
from ap_eval import iou_mat
R = r"<PROJECT_ROOT>\Revision_2026"
CONF = 0.25
BINS = [0, 6, 8, 10, 12, 16, 24, 32, 1e9]


def rows_from(preds, gts, W, H, classes):
    rows = []
    for p, g in gts.items():
        pc, pf, pb = preds[p]
        for x in g:
            c = int(x[0])
            if c not in classes:
                continue
            sz = float(np.sqrt(x[3] * W * x[4] * H))
            best_iou, best_conf, cerr = 0.0, 0.0, np.nan
            sel = np.where(pc == c)[0]
            if len(sel):
                ious = iou_mat(x[None, 1:], pb[sel])[0]
                # prefer confident detections: among IoU>0.1 choose highest conf
                ok = np.where(ious > 0.1)[0]
                if len(ok):
                    j = ok[np.argmax(pf[sel][ok])]
                    best_iou, best_conf = float(ious[j]), float(pf[sel][j])
                    cerr = float(np.hypot((pb[sel][j][0] - x[1]) * W, (pb[sel][j][1] - x[2]) * H))
            rows.append((c, sz, best_iou, best_conf, cerr))
    return np.array(rows, float)


def summarise(rows):
    out = []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        r = rows[(rows[:, 1] >= lo) & (rows[:, 1] < hi)]
        if len(r) == 0:
            continue
        det = (r[:, 2] >= 0.5) & (r[:, 3] >= CONF)
        m = r[(r[:, 3] >= CONF) & ~np.isnan(r[:, 4])]
        out.append(dict(size_lo=lo, size_hi=min(hi, 999), n=int(len(r)), recall=float(det.mean()),
                        n_matched=int(len(m)),
                        mean_iou=float(m[:, 2].mean()) if len(m) else None,
                        median_center_err_px=float(np.median(m[:, 4])) if len(m) else None,
                        median_rel_err=float(np.median(m[:, 4] / m[:, 1])) if len(m) else None))
    return out


if __name__ == '__main__':
    which = sys.argv[1]
    if which == 'deft':
        allrows = []
        for t in range(5):
            f = f"{R}/results/preds_base_f{t}.pkl"
            if not os.path.exists(f):
                continue
            preds = pickle.load(open(f, 'rb'))
            allrows.append(rows_from(preds, load_gts(list(preds)), 1920, 1080, (5, 6, 7)))
        rows = np.concatenate(allrows)
    else:
        w = sys.argv[2]
        files = sorted(glob.glob(R.replace('\\', '/') + "/data/bdd_tl/test/images/*.jpg"))
        preds = predict_list(w, files)
        rows = rows_from(preds, load_gts(files), 1280, 720, (0, 1, 2))
    res = summarise(rows)
    # slope of log(abs error) vs log(size): 0 => scale-independent absolute error
    m = rows[(rows[:, 3] >= CONF) & ~np.isnan(rows[:, 4]) & (rows[:, 4] > 0)]
    slope = float(np.polyfit(np.log(m[:, 1]), np.log(m[:, 4]), 1)[0]) if len(m) > 10 else None
    json.dump({'bins': res, 'loglog_slope_abs_err_vs_size': slope, 'n_gt': int(len(rows))},
              open(f"{R}/results/size_analysis_{which}.json", 'w'), indent=1)
    np.save(f"{R}/results/size_rows_{which}.npy", rows)
    print('loglog slope (abs centre error vs size):', slope)
    for o in res:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()})
