"""Why does the cascade miss small lamps?  Validation drives only (no test frames), CPU only, from the cached predictions.

For every annotated light with a state (red, green, yellow) the outcome at the operating point of precision 0.9 (threshold set on the
validation drives) is one of
  read            a detection of the right state with IoU >= 0.5 and fused score >= threshold
  no crop         the light lies entirely inside no crop of the K = 20 proposals with first stage score >= 0.02
  low score       the second stage found the right state (IoU >= 0.5) but the fused score s2 * s1**beta stayed below the threshold
  wrong state     the second stage found the light only with a wrong state
  not found       inside a crop, but no second stage box with IoU >= 0.5
For the low score cases the first stage score s1 and the second stage score s2 of the best right detection are summarized.
usage: python diag_small_val.py            -> EffDet/results/fix/diag_small_val.json
"""
import os, glob, json, pickle
import numpy as np
from review_common import R, read_flags, frame_records, EMPTY
from review_matched import thr_at_precision
from predict_cache import load_gts
from ap_eval import iou_mat
import bstld_cascade as BC

OUT = f"{R}/EffDet/results/fix"
os.makedirs(OUT, exist_ok=True)
EDGES = [3, 4, 5, 6, 8, 11, 1000]
CATS = ('read', 'no crop', 'low score', 'wrong state', 'not found')


def diagnose(s1, cache, gts, beta, topk=20, t1=0.02):
    pred = BC.assemble(cache, topk, t1, beta)[0]
    thr = thr_at_precision(frame_records(pred, gts), 0.9)
    out = []
    for p, g in gts.items():
        pc, pf, pb = s1[p]
        sel = np.argsort(-pf)[:40]
        win = []
        for rank, k in enumerate(sel[:topk]):
            if pf[k] < t1:
                continue
            cx, cy, w, h = pb[k][0] * 1280, pb[k][1] * 720, pb[k][2] * 1280, pb[k][3] * 720
            side = max(1.6 * max(w, h), 64)
            x0, y0, s = int(round(cx - side / 2)), int(round(cy - side / 2)), max(int(round(side)), 4)
            win.append((x0, y0, s))
        rows = [r for r in cache[p] if r[0] < topk and r[1] >= t1]
        fc, ff, fb = pred.get(p, EMPTY)
        for x in g:
            c = int(x[0])
            if c == 3:
                continue
            gx, gy, gw, gh = x[1] * 1280, x[2] * 720, x[3] * 1280, x[4] * 720
            lamp = min(gw, gh)
            sel_f = np.where((fc == c) & (ff >= thr))[0]
            if len(sel_f) and iou_mat(x[None, 1:], fb[sel_f]).max() >= 0.5:
                out.append((lamp, 'read', np.nan, np.nan)); continue
            inside = any(gx - gw / 2 >= x0 and gy - gh / 2 >= y0 and gx + gw / 2 <= x0 + s and gy + gh / 2 <= y0 + s for x0, y0, s in win)
            if not inside:
                out.append((lamp, 'no crop', np.nan, np.nan)); continue
            best, wrong = None, False
            for rank, c1, cl, cf, bx in rows:
                if not len(cl):
                    continue
                io = iou_mat(x[None, 1:], bx)[0]
                for j in np.where(io >= 0.5)[0]:
                    if cl[j] == c:
                        sc = cf[j] * c1 ** beta
                        if best is None or sc > best[0]:
                            best = (sc, c1, cf[j])
                    else:
                        wrong = True
            if best is not None:
                out.append((lamp, 'low score', best[1], best[2]))
            elif wrong:
                out.append((lamp, 'wrong state', np.nan, np.nan))
            else:
                out.append((lamp, 'not found', np.nan, np.nan))
    return out, thr


if __name__ == '__main__':
    files = sorted(q.replace(chr(92), "/") for q in glob.glob(f"{R}/data/bstld/val/images/*.png"))
    gts = load_gts(files)
    res = {}
    for q in (640, 1280):
        for k in (0, 1, 2):
            suf = '' if k == 0 else f'_seed{k}'
            s1p = f"{R}/results/bstld_s1cache_bstld_n{q}{suf}_val.pkl"
            s2p = f"{R}/results/bstld_s2cache_s16_n{q}{suf}_val.pkl"
            cj = f"{R}/EffDet/results/bstld_cascade_s16_n{q}{suf}.json"
            if not all(os.path.exists(f) for f in (s1p, s2p, cj)):
                continue
            beta = float(json.load(open(cj))['beta'])
            out, thr = diagnose(pickle.load(open(s1p, 'rb')), pickle.load(open(s2p, 'rb')), gts, beta)
            key = f"{q}_seed{k}"
            res[key] = {'threshold': thr, 'bins': {}}
            lam = np.array([o[0] for o in out]); cat = np.array([o[1] for o in out])
            s1v = np.array([o[2] for o in out]); s2v = np.array([o[3] for o in out])
            print(f"{key} threshold {thr:.3f}")
            for a, b in zip(EDGES[:-1], EDGES[1:]):
                m = (lam >= a) & (lam < b)
                n = int(m.sum())
                fr = {c: float((cat[m] == c).mean()) if n else None for c in CATS}
                low = m & (cat == 'low score')
                d = {'n': n, **fr}
                if low.sum():
                    d['low_s1_median'] = float(np.median(s1v[low])); d['low_s2_median'] = float(np.median(s2v[low]))
                    d['low_s1_below_0.2'] = float((s1v[low] < 0.2).mean())
                res[key]['bins'][f"{a}-{b}"] = d
                print(f"  {a:>3}-{b:<4} n {n:4d} | " + ' '.join(f"{c} {100 * fr[c]:4.1f}" for c in CATS) +
                      (f" | low score: median s1 {d['low_s1_median']:.2f} s2 {d['low_s2_median']:.2f}, s1<0.2 {100 * d['low_s1_below_0.2']:.0f}%" if low.sum() else ''), flush=True)
    json.dump(res, open(f"{OUT}/diag_small_val.json", 'w'), indent=1)
