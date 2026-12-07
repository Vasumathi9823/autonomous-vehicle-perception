"""Print the numbers quoted in the manuscript from the result files (single source of truth check)."""
import json, glob, os
import numpy as np
from scipy import stats
R = r"<PROJECT_ROOT>\Revision_2026"
CL = ['3-way-intersection', '4-way-intersection', 'stop', 'pedestrian-crossing', 'car', 'red-light', 'green-light', 'yellow-light', 'slow', 'traffic-light']


def load(prefix, key='test'):
    out = []
    for t in range(5):
        p = f"{R}/results/{prefix}{t}.json"
        if os.path.exists(p):
            d = json.load(open(p)); out.append(d.get(key, d))
    return out


def ms(L, k):
    v = np.array([d[k] for d in L if k in d]); return v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0


for name, L in (('v1 model / v1 labels', load('base_y11n_f')), ('v1 model / corrected labels', load('v1onv2_f')), ('v2 model / corrected', load('v2_base_f'))):
    print('==', name, len(L))
    print('  mAP50 %.3f+-%.3f' % ms(L, 'mAP50'))
    for c in CL:
        k = f'AP50_{c}'
        if all(k in d for d in L):
            print('  %-20s %.3f+-%.3f' % (c, *ms(L, k)))
for s in (0, 1):
    d = json.load(open(f"{R}/results/leaky_orig_s{s}.json"))['test']
    print('leaky seed', s, 'mAP50 %.3f' % d['mAP50'], {k: round(v, 3) for k, v in d.items() if k in ('AP50_red-light', 'AP50_green-light', 'AP50_yellow-light', 'AP50_traffic-light', 'AP50_car')})
    print('   LED', np.mean([d[f'AP50_{c}-light'] for c in ('red', 'green', 'yellow')]))
for t in range(5):
    pass
v1 = load('base_y11n_f'); v1on = load('v1onv2_f'); v2 = load('v2_base_f')
led = lambda L: np.array([np.mean([d[f'AP50_{c}-light'] for c in ('red', 'green', 'yellow')]) for d in L])
print('LED fold-mean v1/v1, v1/v2, v2/v2:', led(v1).mean(), led(v1on).mean(), led(v2).mean())
for pref in ('v2_base_f', 'v2_p2_f', 'v2_bddinit_f', 'v2_res960_f'):
    L = load(pref)
    print(pref, 'Ultralytics fold-mean mAP50 %.3f+-%.3f LED %.3f+-%.3f car %.3f traffic-light %.3f' % (*ms(L, 'mAP50'), led(L).mean(), led(L).std(ddof=1), ms(L, 'AP50_car')[0], ms(L, 'AP50_traffic-light')[0]))
pj = json.load(open(f"{R}/results/pooled_eval.json"))
print('pooled per-fold LED AP50 (own evaluator)')
for s, v in pj['per_fold'].items():
    x = np.array([v[str(t)]['LED_AP50'] for t in range(5)])
    print(' ', s, np.round(x, 3), 'mean %.3f sd %.3f' % (x.mean(), x.std(ddof=1)))
