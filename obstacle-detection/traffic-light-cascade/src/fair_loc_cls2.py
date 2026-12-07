"""Follow up of fair_loc_cls.py.
(1b) A dedicated one class localizer (runs/bstld_h640, bstld_h1280, one run) against the state detector of the same width (run 0),
     both at precision 0.9 set on the validation drives, IoU >= 0.5, same lights.
(2b) Outcome per lamp size with a corrected order, so that wrong colours cannot hide behind a very low score box of the right colour:
     read / wrong colour above threshold / best box right colour below threshold / best box wrong colour below threshold /
     no box / no crop.  A box exists only if its score is at least FLOOR (checked at 0.001 and 0.05).
usage: python fair_loc_cls2.py -> EffDet/results/next/fair_loc_cls2.json
"""
import glob, json, pickle
import numpy as np
from review_common import R, test_files, frame_records, EMPTY
from review_matched import thr_at_precision
from predict_cache import load_gts
from ap_eval import iou_mat
from seed_summary import files_for
import bstld_cascade as BC

files = test_files(); gts = load_gts(files)
vfiles = sorted(q.replace(chr(92), "/") for q in glob.glob(f"{R}/data/bstld/val/images/*.png")); vgts = load_gts(vfiles)
EH = [2, 4, 6, 8, 10, 12, 16, 20, 30, 60]
SB = [(0, 4), (4, 8), (8, 11), (11, 1e9)]


def agnostic(preds):
    out = {}
    for p, (c, f, b) in preds.items():
        if not len(c):
            out[p] = EMPTY; continue
        o = np.argsort(-f, kind='stable'); f, b = f[o], b[o]
        M = iou_mat(b, b); keep = []; alive = np.ones(len(f), bool)
        for i in range(len(f)):
            if alive[i]:
                keep.append(i); alive &= M[i] < 0.5
        out[p] = (np.zeros(len(keep), int), f[keep], b[keep])
    return out


def thr_agnostic(val_ag):
    one = {}
    for p, x in vgts.items():
        y = x.copy()
        if len(y):
            y[:, 0] = 0
        one[p] = y
    rec = frame_records(val_ag, one, classes=(0,))
    f = np.concatenate([r[0][0] for r in rec.values()]); t = np.concatenate([r[0][1] for r in rec.values()]).astype(float)
    o = np.argsort(-f); f, t = f[o], t[o]
    ok = np.where(np.cumsum(t) / np.arange(1, len(t) + 1) >= 0.9)[0]
    return float(f[ok.max()]) if len(ok) else 1.0


res = {}
print('(1b) one class localizer against state detector, one run each, recall by head size at the input')
print('bins           ' + ' '.join(f'{a}-{b}'.rjust(6) for a, b in zip(EH[:-1], EH[1:])) + '   all')
for q in (640, 1280):
    loc_t = agnostic(pickle.load(open(f"{R}/results/bstld_s1cache_bstld_h{q}_test.pkl", 'rb')))
    loc_v = agnostic(pickle.load(open(f"{R}/results/bstld_s1cache_bstld_h{q}_val.pkl", 'rb')))
    st = pickle.load(open(f"{R}/results/bstld_n{q}_test.pkl", 'rb'))
    sv = pickle.load(open(f"{R}/results/bstld_n{q}_val.pkl", 'rb'))
    tl, ts = thr_agnostic(loc_v), thr_at_precision(frame_records(sv, vgts), 0.9)
    rows, tp, n = [], [0, 0], [0, 0]
    for p in files:
        g = gts[p]
        _, lf, lb = loc_t.get(p, EMPTY); sc, sf, sb = st.get(p, EMPTY)
        L = iou_mat(g[:, 1:], lb) if len(lb) and len(g) else np.zeros((len(g), len(lb)))
        S = iou_mat(g[:, 1:], sb) if len(sb) and len(g) else np.zeros((len(g), len(sb)))
        ls = lf >= tl; ss = (sf >= ts) & (sc < 3)
        n[0] += int(ls.sum()); n[1] += int(ss.sum())
        if len(g):
            tp[0] += int((L[:, ls] >= 0.5).any(0).sum())
            tp[1] += int(((S[:, ss] >= 0.5) & (g[:, 0][:, None] == sc[ss][None, :])).any(0).sum())
        for i, x in enumerate(g):
            c = int(x[0])
            if c == 3:
                continue
            head = max(x[3] * 1280, x[4] * 720) * q / 1280.0
            rows.append((head, bool(((L[i] >= 0.5) & ls).any()), bool(((S[i] >= 0.5) & (sc == c) & ss).any())))
    r = np.array(rows, float)
    d = {}
    for j, name in enumerate(('localizer', 'state')):
        col = j + 1
        v = [float(r[(r[:, 0] >= a) & (r[:, 0] < b), col].mean()) if ((r[:, 0] >= a) & (r[:, 0] < b)).sum() >= 40 else None
             for a, b in zip(EH[:-1], EH[1:])]
        d[name] = {'by_head': v, 'all': float(r[:, col].mean()), 'test_precision': tp[j] / max(n[j], 1)}
        print(f'{q:<5}{name:<10}' + ' '.join('     -' if x is None else f'{x:6.2f}' for x in v)
              + f'  {r[:, col].mean():.3f}   (test precision {d[name]["test_precision"]:.3f})')
    res[f'localizer{q}'] = d

CATS = ('read', 'wrong colour above thr', 'right colour below thr', 'wrong colour below thr', 'no box', 'no crop')
res['cats'] = CATS
runs_data = {}
for q in (640, 960, 1280):
    for kind in ('plain', 'cascade'):
        lst = []
        for k in (0, 1, 2):
            pp, pj, cp, cj = files_for(q, k); vs = '' if k == 0 else f'_seed{k}'
            beta = float(json.load(open(cj))['beta'])
            if kind == 'plain':
                test = pickle.load(open(pp, 'rb')); val = pickle.load(open(f"{R}/results/bstld_n{q}{vs}_val.pkl", 'rb')); s1 = None
            else:
                test = BC.assemble(pickle.load(open(cp, 'rb')), 20, 0.02, beta)[0]
                val = BC.assemble(pickle.load(open(f"{R}/results/bstld_s2cache_s16_n{q}{vs}_val.pkl", 'rb')), 20, 0.02, beta)[0]
                s1 = pickle.load(open(f"{R}/results/bstld_s1cache_bstld_n{q}{vs}_test.pkl", 'rb'))
            lst.append((test, thr_at_precision(frame_records(val, vgts), 0.9), s1))
        runs_data[f'{kind}{q}'] = lst

for FLOOR in (0.001, 0.05):
    tab = {}
    for key, lst in runs_data.items():
        per_run = []
        for test, thr, s1 in lst:
            rows = []
            for p in files:
                g = gts[p]
                if not len(g):
                    continue
                pc, pf, pb = test.get(p, EMPTY)
                M = iou_mat(g[:, 1:], pb) if len(pb) else np.zeros((len(g), 0))
                win = []
                if s1 is not None and p in s1:
                    qc, qf, qb = s1[p]
                    for kk in np.argsort(-qf)[:20]:
                        if qf[kk] < 0.02:
                            continue
                        cx, cy, w, h = qb[kk][0] * 1280, qb[kk][1] * 720, qb[kk][2] * 1280, qb[kk][3] * 720
                        side = max(1.6 * max(w, h), 64)
                        win.append((int(round(cx - side / 2)), int(round(cy - side / 2)), max(int(round(side)), 4)))
                for i, x in enumerate(g):
                    c = int(x[0])
                    if c == 3:
                        continue
                    gx, gy, gw, gh = x[1] * 1280, x[2] * 720, x[3] * 1280, x[4] * 720
                    near = (M[i] >= 0.5) & (pf >= FLOOR)
                    if (near & (pc == c) & (pf >= thr)).any():
                        cat = 0
                    elif (near & (pc != c) & (pc < 3) & (pf >= thr)).any():
                        cat = 1
                    elif near.any():
                        idx = np.where(near)[0]
                        cat = 2 if pc[idx[np.argmax(pf[idx])]] == c else 3
                    elif s1 is not None and not any(gx - gw / 2 >= x0 and gy - gh / 2 >= y0 and gx + gw / 2 <= x0 + s and gy + gh / 2 <= y0 + s
                                                    for x0, y0, s in win):
                        cat = 5
                    else:
                        cat = 4
                    rows.append((min(gw, gh), cat))
            r = np.array(rows, float)
            per_run.append([[float((r[(r[:, 0] >= a) & (r[:, 0] < b), 1] == j).mean()) for j in range(len(CATS))] for a, b in SB])
        tab[key] = np.mean(per_run, 0).tolist()
    res[f'outcomes_floor_{FLOOR}'] = tab
    print(f'\n(2b) outcome per lamp size, floor {FLOOR}, mean of 3 runs: ' + ' / '.join(CATS))
    for b, name in ((1, '4-8'), (2, '8-11')):
        print('lamp', name)
        for key, v in tab.items():
            print(f'   {key:<13}' + ' '.join(f'{x:5.2f}' for x in v[b]))
json.dump(res, open(f"{R}/EffDet/results/next/fair_loc_cls2.json", 'w'), indent=1)
