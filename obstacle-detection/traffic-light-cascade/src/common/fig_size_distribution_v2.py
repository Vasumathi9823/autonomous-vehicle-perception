"""Empirical object-size comparison: DEFT LED states vs BDD100K traffic-light states at a 640-pixel detector input."""
import os, json, re, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
R = r"<PROJECT_ROOT>\Revision_2026"
D = R + r"\data\deft_v2"
fo = json.load(open(D + r"\splits\fold_assignment.json"))['fold_of_file']
from PIL import Image
_cache = {}
def IMSZ(f):
    if f not in _cache:
        _cache[f] = Image.open(f"{D}/images/{f}").size
    return _cache[f]
seen = {}
for f in sorted(fo):
    seen.setdefault(re.sub(r'\.rf\..*$', '', f), f)
deft = {5: [], 6: [], 7: []}
for f in seen.values():
    for l in open(f"{D}/labels/{f.rsplit('.', 1)[0]}.txt"):
        p = l.split()
        if p and int(p[0]) in deft:
            Wi, Hi = IMSZ(f)
            sc = 640.0 / max(Wi, Hi)                       # size at the 640-pixel detector input (long side -> 640)
            w, h = float(p[3]) * Wi * sc, float(p[4]) * Hi * sc
            deft[int(p[0])].append(np.sqrt(w * h))
bdd = {0: [], 1: [], 2: []}
for sp in ('train', 'val', 'test'):
    for f in glob.glob(f"{R}/data/bdd_tl/{sp}/labels/*.txt"):
        for l in open(f):
            p = l.split()
            if p:
                w, h = float(p[3]) * 1280, float(p[4]) * 720
                bdd[int(p[0])].append(np.sqrt(w * h) * 640 / 1280)
dn = {5: 'red', 6: 'green', 7: 'yellow'}; bn = {0: 'red', 1: 'green', 2: 'yellow'}
dall = np.concatenate([deft[k] for k in deft]); ball = np.concatenate([bdd[k] for k in bdd])
res = {'deft_led_n': len(dall), 'bdd_tl_n': len(ball),
       'deft_median': float(np.median(dall)), 'bdd_median': float(np.median(ball)),
       'deft_p10_p90': [float(np.percentile(dall, 10)), float(np.percentile(dall, 90))],
       'bdd_p10_p90': [float(np.percentile(ball, 10)), float(np.percentile(ball, 90))],
       'frac_below_16px_deft': float((dall < 16).mean()), 'frac_below_16px_bdd': float((ball < 16).mean()),
       'frac_below_8px_deft': float((dall < 8).mean()), 'frac_below_8px_bdd': float((ball < 8).mean()),
       'ks_stat': float(stats.ks_2samp(dall, ball).statistic),
       'per_class_median_deft': {dn[k]: float(np.median(v)) for k, v in deft.items()},
       'per_class_median_bdd': {bn[k]: float(np.median(v)) for k, v in bdd.items()}}
bins = np.linspace(0, 40, 41)
pd_, _ = np.histogram(dall, bins, density=True); pb_, _ = np.histogram(ball, bins, density=True)
m = 0.5 * (pd_ + pb_)
def kl(a, b):
    a, b = a + 1e-12, b + 1e-12
    return float(np.sum(a * np.log(a / b)) / 1.0)
res['jsd'] = float(0.5 * kl(pd_ / pd_.sum(), m / m.sum()) + 0.5 * kl(pb_ / pb_.sum(), m / m.sum()))
json.dump(res, open(R + r"\results\size_distribution_v2.json", 'w'), indent=1)
print(json.dumps(res, indent=1))

plt.rcParams.update({'font.size': 8, 'font.family': 'serif'})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
ax[0].hist(dall, bins, density=True, alpha=0.6, label=f'DEFT LED states (n={len(dall)})', color='tab:blue')
ax[0].hist(ball, bins, density=True, alpha=0.6, label=f'BDD100K traffic lights (n={len(ball)})', color='tab:orange')
ax[0].axvline(16, color='k', ls=':', lw=0.8)
ax[0].set_xlabel(r'object size $\sqrt{w h}$ at 640 px input (px)'); ax[0].set_ylabel('density'); ax[0].legend(frameon=False, fontsize=6.5)
ax[0].set_title('(a) pooled size distributions')
cols = {'red': 'tab:red', 'green': 'tab:green', 'yellow': 'goldenrod'}
for k, v in deft.items():
    ax[1].hist(v, bins, histtype='step', density=True, color=cols[dn[k]], lw=1.4, label=f'DEFT {dn[k]}')
for k, v in bdd.items():
    ax[1].hist(v, bins, histtype='step', density=True, color=cols[bn[k]], lw=1.0, ls='--', label=f'BDD {bn[k]}')
ax[1].set_xlabel(r'$\sqrt{w h}$ (px)'); ax[1].legend(frameon=False, fontsize=5.5, ncol=2); ax[1].set_title('(b) per-state distributions')
plt.tight_layout(); plt.savefig(R + r"\figures\fig_size_distribution_v2.png", dpi=300); plt.savefig(R + r"\figures\fig_size_distribution_v2.pdf")
