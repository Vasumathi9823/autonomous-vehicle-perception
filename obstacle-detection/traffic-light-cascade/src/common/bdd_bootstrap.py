"""Paired image-level bootstrap for the BDD100K traffic-light test split (plain detector vs cascade). Writes results/bdd_bootstrap.json."""
import os, sys, json, pickle, glob
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import pooled_eval as P
from predict_cache import load_gts

R = P.R
SUF = os.environ.get('BDD_SUFFIX', '')
B = R.replace(chr(92), '/') + '/data/bdd_tl'
files = sorted(g.replace(chr(92), '/') for g in glob.glob(f"{B}/test/images/*.jpg"))
gts = load_gts(files)
d = pickle.load(open(f"{R}/results/preds_bdd_test{SUF}.pkl", 'rb'))
recs = {k: {c: P.match_records(d[k], gts, files, c, 0.5) for c in (0, 1, 2)} for k in ('base', 'cascade')}
rng = np.random.default_rng(0)
n = len(files)
mean_ap = lambda k, w: float(np.nanmean([P.weighted_ap(recs[k][c], w) for c in (0, 1, 2)]))
out = {'n_images': n, 'base': mean_ap('base', np.ones(n)), 'cascade': mean_ap('cascade', np.ones(n))}
diff, per = [], {c: [] for c in (0, 1, 2)}
for b in range(1000):
    w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
    diff.append(mean_ap('cascade', w) - mean_ap('base', w))
    for c in (0, 1, 2):
        per[c].append(P.weighted_ap(recs['cascade'][c], w) - P.weighted_ap(recs['base'][c], w))
out['diff'] = float(np.mean(diff)); out['diff_ci95'] = [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]
out['per_class_diff_ci95'] = {str(c): [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for c, v in per.items()}
json.dump(out, open(f"{R}/results/bdd_bootstrap{SUF}.json", 'w'), indent=1)
print(json.dumps(out, indent=1))
