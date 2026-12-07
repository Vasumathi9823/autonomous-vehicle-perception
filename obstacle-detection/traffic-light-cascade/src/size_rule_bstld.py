"""CPU only, reads cached predictions. BSTLD official test: how many pixels does FINDING a light need and how many does READING its state need.

Plain detectors (input 640, 960, 1280): a light counts as read when a detection of the right state, confidence >= 0.25, IoU >= 0.5 exists.
   size variable = lamp diameter at the network input, d_in = min(w, h) * q / 1280.
Two step detector (first stage 640, 960, 1280, top 20 proposals, score >= 0.02, crop side max(1.6 * longest side, 64) px, crop resized to 160):
   found  = the whole light lies inside one crop.                      size variable = head length at the first stage input, L_in = max(w, h) * q1 / 1280
   read   = given found, the second stage returns the right state with confidence >= 0.25 and IoU >= 0.5 from that crop.
            size variable = lamp diameter inside the crop, d_crop = min(w, h) * 160 / c
Writes EffDet/results/size_rule_bstld.json.  usage: python size_rule_bstld.py
"""
import glob, json, pickle, sys
import numpy as np
from scipy.optimize import minimize

R = "<PROJECT_ROOT>/Revision_2026"
sys.path.insert(0, R + "/code")
from predict_cache import load_gts

W0, H0, CROP, SCALE, MIN_SIDE, TOPK, FLOOR, CONF = 1280, 720, 160, 1.6, 64, 20, 0.02, 0.25
files = sorted(q.replace(chr(92), "/") for q in glob.glob(f"{R}/data/bstld/test/images/*.png"))
gts = load_gts(files)


def iou(a, B):
    """a: (4,) xywh px, B: (n, 4) xywh px."""
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = B[:, 0] - B[:, 2] / 2, B[:, 1] - B[:, 3] / 2, B[:, 0] + B[:, 2] / 2, B[:, 1] + B[:, 3] / 2
    iw = np.clip(np.minimum(ax1, bx1) - np.maximum(ax0, bx0), 0, None)
    ih = np.clip(np.minimum(ay1, by1) - np.maximum(ay0, by0), 0, None)
    inter = iw * ih
    return inter / (a[2] * a[3] + B[:, 2] * B[:, 3] - inter + 1e-9)


px = lambda b: np.stack([b[:, 0] * W0, b[:, 1] * H0, b[:, 2] * W0, b[:, 3] * H0], 1) if len(b) else np.zeros((0, 4))
lights = []  # (file, cls, box px)
for f in files:
    for g in gts[f]:
        if int(g[0]) in (0, 1, 2):
            lights.append((f, int(g[0]), px(g[None, 1:])[0]))
lamp = np.array([min(b[2], b[3]) for _, _, b in lights])
head = np.array([max(b[2], b[3]) for _, _, b in lights])
out = {'n_lights': len(lights), 'lamp_native_px_quantiles_10_50_90': np.percentile(lamp, [10, 50, 90]).round(2).tolist(),
       'head_native_px_quantiles_10_50_90': np.percentile(head, [10, 50, 90]).round(2).tolist(), 'plain': {}, 'two_step': {}}

for q in (640, 960, 1280):
    pr = pickle.load(open(f"{R}/results/bstld_n{q}_test.pkl", 'rb'))
    ok = []
    for f, c, b in lights:
        pc, pf, pb = pr[f]
        m = (pc == c) & (pf >= CONF)
        ok.append(bool(m.any() and iou(b, px(pb[m])).max() >= 0.5))
    out['plain'][q] = {'d_in': (lamp * q / W0).round(3).tolist(), 'L_in': (head * q / W0).round(3).tolist(), 'read': ok}
    print('plain', q, 'recall', round(float(np.mean(ok)), 3), flush=True)

for q in (640, 960, 1280):
    s1 = pickle.load(open(f"{R}/results/bstld_s1cache_bstld_n{q}_test.pkl", 'rb'))
    s2 = pickle.load(open(f"{R}/results/bstld_s2cache_s16_n{q}_test.pkl", 'rb'))
    found, read, dcrop, native_ok = [], [], [], []
    for f, c, b in lights:
        pc, pf, pb = s1[f]
        sel = np.argsort(-pf)[:40]
        rows = {r[0]: r for r in s2[f]}
        best = None
        for rank, k in enumerate(sel[:TOPK]):
            if pf[k] < FLOOR:
                continue
            p = px(pb[k][None])[0]
            side = max(SCALE * max(p[2], p[3]), MIN_SIDE)
            x0, y0 = p[0] - side / 2, p[1] - side / 2
            inside = x0 <= b[0] - b[2] / 2 and y0 <= b[1] - b[3] / 2 and b[0] + b[2] / 2 <= x0 + side and b[1] + b[3] / 2 <= y0 + side
            if not inside:
                continue
            r = rows.get(rank)
            hit = False
            if r is not None and len(r[2]):
                m = (r[2] == c) & (r[3] >= CONF)
                hit = bool(m.any() and iou(b, px(r[4][m])).max() >= 0.5)
            if best is None or (hit and not best[1]):
                best = (side, hit)
            if hit:
                break
        found.append(best is not None)
        read.append(bool(best and best[1]))
        dcrop.append(float(min(b[2], b[3]) * CROP / best[0]) if best else float('nan'))
    out['two_step'][q] = {'L_in': (head * q / W0).round(3).tolist(), 'found': found, 'read': read, 'd_crop': np.round(dcrop, 3).tolist()}
    fr, rd = np.array(found), np.array(read)
    print('two step', q, 'found', round(fr.mean(), 3), 'read given found', round(rd[fr].mean(), 3), 'read overall', round(rd.mean(), 3),
          'median d_crop', round(float(np.nanmedian(dcrop)), 2), flush=True)


def fit(x, y):
    """logistic p = 1 / (1 + exp(-(x - x50) / tau)), maximum likelihood."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]

    def nll(t):
        p = np.clip(1 / (1 + np.exp(-(x - t[0]) / abs(t[1]))), 1e-6, 1 - 1e-6)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p)).sum()
    t = minimize(nll, [np.median(x), 1.0], method='Nelder-Mead').x
    x50, tau = float(t[0]), float(abs(t[1]))
    return {'x50': x50, 'tau': tau, 'x90': x50 + tau * np.log(9), 'n': int(len(x))}


fits = {}
for q in (640, 960, 1280):
    fits[f'plain_{q}_read_vs_d_in'] = fit(out['plain'][q]['d_in'], out['plain'][q]['read'])
    fits[f'plain_{q}_read_vs_L_in'] = fit(out['plain'][q]['L_in'], out['plain'][q]['read'])
    fits[f'two_{q}_found_vs_L_in'] = fit(out['two_step'][q]['L_in'], out['two_step'][q]['found'])
    f_ = np.array(out['two_step'][q]['found'])
    fits[f'two_{q}_read_vs_d_crop_given_found'] = fit(np.array(out['two_step'][q]['d_crop'])[f_], np.array(out['two_step'][q]['read'])[f_])
fits['plain_pooled_read_vs_d_in'] = fit(sum((out['plain'][q]['d_in'] for q in (640, 960, 1280)), []), sum((out['plain'][q]['read'] for q in (640, 960, 1280)), []))
fits['plain_pooled_read_vs_L_in'] = fit(sum((out['plain'][q]['L_in'] for q in (640, 960, 1280)), []), sum((out['plain'][q]['read'] for q in (640, 960, 1280)), []))
fits['two_pooled_found_vs_L_in'] = fit(sum((out['two_step'][q]['L_in'] for q in (640, 960, 1280)), []), sum((out['two_step'][q]['found'] for q in (640, 960, 1280)), []))
fd = sum(([d for d, f in zip(out['two_step'][q]['d_crop'], out['two_step'][q]['found']) if f] for q in (640, 960, 1280)), [])
rd = sum(([r for r, f in zip(out['two_step'][q]['read'], out['two_step'][q]['found']) if f] for q in (640, 960, 1280)), [])
fits['two_pooled_read_vs_d_crop_given_found'] = fit(fd, rd)
out['fits'] = fits
for k, v in fits.items():
    print(f"{k:42s} x50 {v['x50']:.2f}  tau {v['tau']:.2f}  x90 {v['x90']:.2f}  n {v['n']}")
# reading versus native lamp diameter (information limit), given found, first stage 1280
f_ = np.array(out['two_step'][1280]['found'])
r_ = np.array(out['two_step'][1280]['read'])
bins = [0, 3, 4, 5, 6, 8, 11, 16, 1e9]
out['read_given_found_vs_native_lamp_1280'] = [(bins[i], bins[i + 1], int(((lamp >= bins[i]) & (lamp < bins[i + 1]) & f_).sum()),
                                                 float(r_[(lamp >= bins[i]) & (lamp < bins[i + 1]) & f_].mean()) if (((lamp >= bins[i]) & (lamp < bins[i + 1]) & f_).sum()) else None)
                                                for i in range(len(bins) - 1)]
print('read given found vs native lamp (1280 first stage):', out['read_given_found_vs_native_lamp_1280'])
json.dump(out, open(f"{R}/EffDet/results/size_rule_bstld.json", 'w'))
print('quantiles lamp', out['lamp_native_px_quantiles_10_50_90'], 'head', out['head_native_px_quantiles_10_50_90'])
