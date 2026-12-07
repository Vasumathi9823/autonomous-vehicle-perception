"""Trace how raw Roboflow class names were mapped into the merged DEFT_OD_Dataset_05_03 labels (same file name).
For every merged box we find the raw box with the same coordinates and tabulate raw class name -> merged class name."""
import os, glob, yaml, collections
import numpy as np
B = r"<PROJECT_ROOT>"
MERGED = B + r"\DEFT_OD_Dataset_05_03"
UN = ['3way', '4way', 'stop', 'pedx', 'car', 'red', 'green', 'yellow', 'slow', 'tlight']
RAW = ['DEFT-HD-Images-2', 'DEFT-HD-Images-3', 'DEFT-HD-Images-4', 'deft-object-detection-2', 'deft-object-detection-3',
       'DETF-TRAFFIC-SIGN-DETECTION-1', 'DETF-TRAFFIC-SIGN-DETECTION-6']
raw_index = {}
for d in RAW:
    names = yaml.safe_load(open(f"{B}/{d}/data.yaml"))['names']
    for sp in ('train', 'valid', 'test'):
        for f in glob.glob(f"{B}/{d}/{sp}/labels/*.txt"):
            raw_index.setdefault(os.path.basename(f), []).append((d, names, f))
print('raw label files indexed:', len(raw_index))
tab = collections.defaultdict(collections.Counter)
nomatch = 0; total = 0
for sp in ('train', 'val', 'test'):
    for f in glob.glob(f"{MERGED}/{sp}/labels/*.txt"):
        bn = os.path.basename(f)
        for pre in ('deft-hd-images_', 'deft-object-detection_', 'detf-traffic-sign-detection_'):
            if bn.startswith(pre):
                bn = bn[len(pre):]; proj = pre
        if bn not in raw_index:
            nomatch += 1
            continue
        mer = [l.split() for l in open(f) if l.strip()]
        for d, names, rf in raw_index[bn]:
            if d.lower().replace('-', '_').split('_')[0:2] != proj.rstrip('_').replace('-', '_').split('_')[0:2]:
                continue
            raw = [l.split() for l in open(rf) if l.strip()]
            for m in mer:
                if len(m) != 5:
                    continue
                mc = int(m[0]); mv = np.array(list(map(float, m[1:])))
                for r in raw:
                    if len(r) != 5:
                        continue
                    if np.allclose(mv, np.array(list(map(float, r[1:]))), atol=2e-3):
                        tab[(d, names[int(r[0])])][UN[mc]] += 1
                        total += 1
                        break
print('merged files without raw twin:', nomatch, '| boxes traced:', total)
for (d, rn), c in sorted(tab.items()):
    print(f"{d:34s} {rn:24s} ->", dict(c))
