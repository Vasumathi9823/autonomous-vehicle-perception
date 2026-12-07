"""Aggregate result JSONs: mean +- std over folds, paired differences vs a reference configuration."""
import json, glob, os, re, sys, collections
import numpy as np
from scipy import stats
R = r"<PROJECT_ROOT>\Revision_2026"
LED = ['AP50_red-light', 'AP50_green-light', 'AP50_yellow-light']
KEYS = ['mAP50', 'mAP50_95'] + LED + ['AP50_traffic-light', 'AP50_car']


def load():
    res = collections.defaultdict(dict)
    for p in glob.glob(R + r"\results\*.json"):
        b = os.path.basename(p)[:-5]
        try:
            d = json.load(open(p))
        except Exception:
            continue
        if 'test' not in d:
            continue
        m = re.match(r'(.+?)_f(\d)$', b)
        if m:
            res[m.group(1)][int(m.group(2))] = d['test']
        else:
            res[b][0] = d['test']
    return res


def metric(d, k):
    if k == 'LED_mean':
        return float(np.mean([d[x] for x in LED]))
    return d.get(k, np.nan)


def table(res, cfgs, keys=('mAP50', 'LED_mean', 'AP50_red-light', 'AP50_green-light', 'AP50_yellow-light')):
    print(f"{'config':28s} n  " + "  ".join(f"{k[:16]:>16s}" for k in keys))
    for c in cfgs:
        if c not in res:
            continue
        folds = sorted(res[c])
        row = []
        for k in keys:
            v = np.array([metric(res[c][f], k) for f in folds])
            row.append(f"{v.mean():.3f}+-{v.std(ddof=1) if len(v)>1 else 0:.3f}")
        print(f"{c:28s} {len(folds)}  " + "  ".join(f"{x:>16s}" for x in row))


def paired(res, a, b, key='LED_mean'):
    fa, fb = res.get(a, {}), res.get(b, {})
    common = sorted(set(fa) & set(fb))
    if len(common) < 2:
        return None
    d = np.array([metric(fb[f], key) - metric(fa[f], key) for f in common])
    t = stats.ttest_1samp(d, 0.0) if len(d) > 1 else None
    ci = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d)) if len(d) > 1 else (np.nan, np.nan)
    return dict(n=len(d), mean_diff=float(d.mean()), ci95=(float(ci[0]), float(ci[1])), p=float(t.pvalue) if t else None)


if __name__ == '__main__':
    res = load()
    cfgs = sorted(res)
    table(res, cfgs)
    ref = sys.argv[1] if len(sys.argv) > 1 else 'base_y11n'
    for c in cfgs:
        if c != ref:
            for k in ('mAP50', 'LED_mean', 'AP50_green-light'):
                pr = paired(res, ref, c, k)
                if pr:
                    print(f"paired {c} - {ref} [{k}]: diff {pr['mean_diff']:+.3f} CI95 [{pr['ci95'][0]:+.3f},{pr['ci95'][1]:+.3f}] p={pr['p']:.3f} n={pr['n']}")
