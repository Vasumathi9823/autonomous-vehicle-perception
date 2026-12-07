"""Check of two claims, BSTLD test video, thresholds from the validation drives, mean of three runs. Cached predictions only.

(1) Does localization need fewer pixels than state classification when both are judged by the SAME criterion?
    state        a detection of the right state, IoU >= 0.5, score >= threshold for precision 0.9 on validation (as in the paper)
    localization any detection (class ignored, class agnostic NMS), IoU >= 0.5, score >= threshold for class agnostic precision 0.9
    The draft instead used the proposal recall (inside one of the top 20 crops at score >= 0.02), a far more lenient criterion.
(2) Where are the lights lost, baseline against cascade, by lamp size (shorter box side)?
    read / below threshold (right state, IoU >= 0.5, score too low) / wrong state only / no box / no crop (cascade only)
usage: python fair_loc_cls.py  -> EffDet/results/next/fair_loc_cls.json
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
CATS = ('read', 'below threshold', 'wrong state only', 'no box', 'no crop')


def agnostic(preds):
    out = {}
    for p, (c, f, b) in preds.items():
        if not len(c):
            out[p] = EMPTY; continue
        o = np.argsort(-f, kind='stable'); f, b = f[o], b[o]
        M = iou_mat(b, b); keep = []
        alive = np.ones(len(f), bool)
        for i in range(len(f)):
            if alive[i]:
                keep.append(i); alive &= M[i] < 0.5
        out[p] = (np.zeros(len(keep), int), f[keep], b[keep])
    return out


def one_class(g):
    out = {}
    for p, x in g.items():
        y = x.copy()
        if len(y):
            y[:, 0] = 0
        out[p] = y
    return out


def thr_agnostic(val_ag):
    rec = frame_records(val_ag, one_class(vgts), classes=(0,))
    f = np.concatenate([r[0][0] for r in rec.values()]); t = np.concatenate([r[0][1] for r in rec.values()]).astype(float)
    o = np.argsort(-f); f, t = f[o], t[o]
    ok = np.where(np.cumsum(t) / np.arange(1, len(t) + 1) >= 0.9)[0]
    return float(f[ok.max()]) if len(ok) else 1.0


def rows_for(pred, ag, thr_s, thr_l, s1=None):
    rows = []   # (lamp, head, state_hit, loc_hit, loc_hit_at_state_threshold, category)
    for p in files:
        g = gts[p]
        if not len(g):
            continue
        pc, pf, pb = pred.get(p, EMPTY); _, af, ab = ag.get(p, EMPTY)
        win = []
        if s1 is not None and p in s1:
            qc, qf, qb = s1[p]
            for k in np.argsort(-qf)[:20]:
                if qf[k] < 0.02:
                    continue
                cx, cy, w, h = qb[k][0] * 1280, qb[k][1] * 720, qb[k][2] * 1280, qb[k][3] * 720
                side = max(1.6 * max(w, h), 64)
                win.append((int(round(cx - side / 2)), int(round(cy - side / 2)), max(int(round(side)), 4)))
        M = iou_mat(g[:, 1:], pb) if len(pb) else np.zeros((len(g), 0))
        A = iou_mat(g[:, 1:], ab) if len(ab) else np.zeros((len(g), 0))
        for i, x in enumerate(g):
            c = int(x[0])
            if c == 3:
                continue
            gx, gy, gw, gh = x[1] * 1280, x[2] * 720, x[3] * 1280, x[4] * 720
            near = M[i] >= 0.5
            right = near & (pc == c)
            state = bool((right & (pf >= thr_s)).any())
            loc = bool(((A[i] >= 0.5) & (af >= thr_l)).any())
            loc_s = bool(((A[i] >= 0.5) & (af >= thr_s)).any())
            if state:
                cat = 'read'
            elif s1 is not None and not any(gx - gw / 2 >= x0 and gy - gh / 2 >= y0 and gx + gw / 2 <= x0 + s and gy + gh / 2 <= y0 + s for x0, y0, s in win):
                cat = 'no crop'
            elif right.any():
                cat = 'below threshold'
            elif near.any():
                cat = 'wrong state only'
            else:
                cat = 'no box'
            rows.append((min(gw, gh), max(gw, gh), state, loc, loc_s, CATS.index(cat)))
    return np.array(rows, float)


def head_curve(r, q, col):
    x = r[:, 1] * q / 1280.0
    return [float(r[(x >= a) & (x < b), col].mean()) if ((x >= a) & (x < b)).sum() >= 40 else None for a, b in zip(EH[:-1], EH[1:])]


res = {'head_edges_at_input': EH, 'cats': CATS, 'lamp_bins': ['<4', '4-8', '8-11', '>=11']}
for q in (640, 960, 1280):
    for kind in ('plain', 'cascade'):
        runs = []
        for k in (0, 1, 2):
            pp, pj, cp, cj = files_for(q, k); vs = '' if k == 0 else f'_seed{k}'
            beta = float(json.load(open(cj))['beta'])
            if kind == 'plain':
                test = pickle.load(open(pp, 'rb')); val = pickle.load(open(f"{R}/results/bstld_n{q}{vs}_val.pkl", 'rb')); s1 = None
            else:
                test = BC.assemble(pickle.load(open(cp, 'rb')), 20, 0.02, beta)[0]
                val = BC.assemble(pickle.load(open(f"{R}/results/bstld_s2cache_s16_n{q}{vs}_val.pkl", 'rb')), 20, 0.02, beta)[0]
                s1 = pickle.load(open(f"{R}/results/bstld_s1cache_bstld_n{q}{vs}_test.pkl", 'rb'))
            thr_s = thr_at_precision(frame_records(val, vgts), 0.9)
            thr_l = thr_agnostic(agnostic(val))
            r = rows_for(test, agnostic(test), thr_s, thr_l, s1)
            runs.append({'thr_state': thr_s, 'thr_loc': thr_l, 'state': float(r[:, 2].mean()), 'loc': float(r[:, 3].mean()),
                         'loc_same_score': float(r[:, 4].mean()),
                         'state_by_head': head_curve(r, q, 2), 'loc_by_head': head_curve(r, q, 3),
                         'cats': [[float((r[(r[:, 0] >= a) & (r[:, 0] < b), 5] == j).mean()) for j in range(len(CATS))] for a, b in SB]})
            print(q, kind, 'run', k, 'state %.3f loc %.3f (thr %.3f / %.3f)' % (runs[-1]['state'], runs[-1]['loc'], thr_s, thr_l), flush=True)
        res[f'{kind}{q}'] = runs
json.dump(res, open(f"{R}/EffDet/results/next/fair_loc_cls.json", 'w'), indent=1)


def mean(runs, key):
    a = np.array([[np.nan if v is None else v for v in np.ravel(np.array(r[key], dtype=object))] for r in runs], float)
    return a.mean(0)


print('\n(1) Recall by head size at the network input, same criterion for both (baseline, mean of 3 runs)')
print('bins      ' + ' '.join(f'{a}-{b}'.rjust(6) for a, b in zip(EH[:-1], EH[1:])))
for q in (640, 960, 1280):
    for name, key in (('localize', 'loc_by_head'), ('state', 'state_by_head')):
        v = mean(res[f'plain{q}'], key)
        print(f'{q:<5}{name:<9}' + ' '.join('     -' if np.isnan(x) else f'{x:6.2f}' for x in v))
for q in (640, 960, 1280):
    for kind in ('plain', 'cascade'):
        rr = res[f'{kind}{q}']
        print(f'overall {kind:<8}{q}: localize {mean(rr, "loc")[0]:.3f}  state {mean(rr, "state")[0]:.3f}  localize at the state score threshold {mean(rr, "loc_same_score")[0]:.3f}')
print('\n(2) Share of lights by outcome, per lamp size (mean of 3 runs):', ' / '.join(CATS))
for b, name in enumerate(res['lamp_bins']):
    print('lamp', name)
    for q in (640, 960, 1280):
        for kind in ('plain', 'cascade'):
            v = np.mean([r['cats'][b] for r in res[f'{kind}{q}']], 0)
            print(f'   {kind:<8}{q:<5}' + ' '.join(f'{x:5.2f}' for x in v))
