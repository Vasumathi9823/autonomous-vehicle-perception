"""Pooled out-of-fold comparison of detector systems (accuracy side of the accuracy versus compute plot).

Every system is a set of cached test predictions  results/preds_<tag>_f{0..4}.pkl  on the corrected DEFT-v2 folds.
Reuses the evaluator of the main study (Ultralytics-equivalent matching) and the cluster bootstrap over the 156 source groups.
usage: python frontier.py TAG[:label] [TAG[:label] ...]   e.g.  python frontier.py v2base:n640 v2s640:s640 v2cascade:cascade
Writes EffDet/results/frontier.json and prints a table with 95 percent intervals and paired differences to the first system.
"""
import os, sys, json, pickle
import numpy as np
R = r"<PROJECT_ROOT>\Revision_2026"
sys.path.insert(0, R + r"\code")
from pooled_eval import match_records, weighted_ap, group_of, D, LED
from predict_cache import load_gts

files = []
for t in range(5):
    files += [l.strip() for l in open(f"{D}/splits/fold{t}_test.txt") if l.strip()]
gts = load_gts(files)
if os.environ.get('GT_VER') == 'v3':        # second label audit: LED boxes without an LED removed (data/deft_v3), predictions are keyed by the v2 image paths
    g3 = load_gts([f.replace('data/deft_v2', 'data/deft_v3') for f in files])
    gts = {f: g3[f.replace('data/deft_v2', 'data/deft_v3')] for f in files}
    print('ground truth: DEFT-v3')
grp = [group_of(f) for f in files]
gid = {g: k for k, g in enumerate(sorted(set(grp), key=str))}
gi = np.array([gid[g] for g in grp]); G = len(gid)


def load(tag):
    out = {}
    for t in range(5):
        out.update({k.replace('data/deft_v3', 'data/deft_v2'): v for k, v in pickle.load(open(f"{R}/results/preds_{tag}_f{t}.pkl", 'rb')).items()})
    return out


def recs_for(tag):
    pr = load(tag)
    miss = [f for f in files if f not in pr]
    assert not miss, f'{tag}: {len(miss)} frames missing'
    return {c: {round(float(th), 2): match_records(pr, gts, files, c, th) for th in np.arange(0.5, 0.96, 0.05)} for c in LED}


def led(recs, w, th=0.5):
    return float(np.nanmean([weighted_ap(recs[c][th], w) for c in LED]))


def led_5095(recs, w):
    return float(np.nanmean([np.nanmean([weighted_ap(recs[c][round(float(t), 2)], w) for t in np.arange(0.5, 0.96, 0.05)]) for c in LED]))


if __name__ == '__main__':
    specs = [a.split(':') + [None] for a in sys.argv[1:]]
    specs = [(s[0], s[1] if s[1] else s[0]) for s in specs]
    ones = np.ones(len(files))
    rng = np.random.default_rng(0)
    B = 1000
    mult = rng.multinomial(G, np.ones(G) / G, size=B)             # group resampling counts
    W = mult[:, gi].astype(float)                                 # per image weights for each bootstrap draw
    R_ = {}
    for tag, lab in specs:
        R_[lab] = recs_for(tag)
        print('matched', lab, flush=True)
    res, boots = {}, {}
    for lab, rc in R_.items():
        boots[lab] = np.array([led(rc, W[b]) for b in range(B)])
        res[lab] = {'LED_AP50': led(rc, ones), 'LED_AP50_95': led_5095(rc, ones),
                    'red': weighted_ap(rc[5][0.5], ones), 'green': weighted_ap(rc[6][0.5], ones), 'yellow': weighted_ap(rc[7][0.5], ones),
                    'AP50_ci95': np.percentile(boots[lab], [2.5, 97.5]).tolist()}
    first = specs[0][1]
    for lab in res:
        if lab != first:
            d = boots[lab] - boots[first]
            res[lab]['diff_vs_' + first] = float(res[lab]['LED_AP50'] - res[first]['LED_AP50'])
            res[lab]['diff_ci95'] = np.percentile(d, [2.5, 97.5]).tolist()
    for lab, r in res.items():
        s = f"{lab:14s} LED AP50 {r['LED_AP50']:.3f} [{r['AP50_ci95'][0]:.3f},{r['AP50_ci95'][1]:.3f}]  AP50:95 {r['LED_AP50_95']:.3f}  red {r['red']:.3f} green {r['green']:.3f} yellow {r['yellow']:.3f}"
        if 'diff_ci95' in r:
            s += f"  diff vs {first} {r['diff_vs_' + first]:+.3f} [{r['diff_ci95'][0]:+.3f},{r['diff_ci95'][1]:+.3f}]"
        print(s)
    p = R + r"\EffDet\results\frontier.json"
    old = json.load(open(p)) if os.path.exists(p) else {}
    old.update(res)
    json.dump(old, open(p, 'w'), indent=1)
