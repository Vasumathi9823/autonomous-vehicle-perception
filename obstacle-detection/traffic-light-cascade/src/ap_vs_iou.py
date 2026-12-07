"""LED AP at several IoU thresholds (0.2 to 0.7) for cached systems, audited labels.  usage: python ap_vs_iou.py TAG [TAG ...]"""
import sys, pickle
import numpy as np
R = r"<PROJECT_ROOT>\Revision_2026"
sys.path.insert(0, R + r"\code")
from pooled_eval import match_records, weighted_ap, D, LED
from predict_cache import load_gts
files = []
for t in range(5):
    files += [l.strip() for l in open(f"{D}/splits/fold{t}_test.txt") if l.strip()]
g3 = load_gts([f.replace('data/deft_v2', 'data/deft_v3') for f in files])
gts = {f: g3[f.replace('data/deft_v2', 'data/deft_v3')] for f in files}
w = np.ones(len(files))
ths = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
print('system'.ljust(16), ' '.join(f'IoU{t:.1f}'.rjust(7) for t in ths))
for tag in sys.argv[1:]:
    pr = {}
    for t in range(5):
        pr.update({k.replace('data/deft_v3', 'data/deft_v2'): v for k, v in pickle.load(open(f"{R}/results/preds_{tag}_f{t}.pkl", 'rb')).items()})
    out = []
    for th in ths:
        out.append(np.mean([weighted_ap(match_records(pr, gts, files, c, th), w) for c in LED]))
    print(tag.ljust(16), ' '.join(f'{x:7.3f}' for x in out), flush=True)
