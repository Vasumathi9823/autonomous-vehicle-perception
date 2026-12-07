"""Size specific AP on the BSTLD official test video for the plain detectors and the cascade (uses cached predictions, CPU only).
usage: python bstld_size_bins.py"""
import sys, glob, pickle, json
import numpy as np
R = "<PROJECT_ROOT>/Revision_2026"
sys.path.insert(0, R + "/EffDet/code"); sys.path.insert(0, R + "/code")
from size_bins import score_bins
import bstld_cascade as BC
files = sorted(q.replace(chr(92), "/") for q in glob.glob(f"{R}/data/bstld/test/images/*.png"))
systems = {}
for run in ('bstld_n640', 'bstld_n960', 'bstld_n1280'):
    systems['plain ' + run[6:]] = pickle.load(open(f"{R}/results/{run}_test.pkl", 'rb'))
for tag, name in (('s16_n640', 'cascade n640'), ('s16_n960', 'cascade n960'), ('s16_n1280', 'cascade n1280')):
    cache = pickle.load(open(f"{R}/results/bstld_s2cache_{tag}_test.pkl", 'rb'))
    systems[name], _ = BC.assemble(cache, 20, 0.02, 0.5)
out = {}
for name, pr in systems.items():
    out[name] = score_bins(pr, files)
    print(name.ljust(14), '  '.join(f"{b}: {v['mAP50']:.3f} (n={v['n_gt']})" for b, v in out[name].items()), flush=True)
json.dump(out, open(f"{R}/EffDet/results/bstld_size_bins_all.json", 'w'), indent=1)
