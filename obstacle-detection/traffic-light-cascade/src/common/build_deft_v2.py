"""DEFT-v2: provenance-corrected labels.

Root cause found by tracing every merged box back to its raw Roboflow export (trace_class_mapping*.py): for the project
'deft-object-detection' (export v3, 13 class names) the merge used class indices of an 11-name export, shifting classes
(pedestrian-sign -> red-light, stop -> traffic-light, traffc-light -> yellow-light, ...) and dropping the genuine
red/green/yellow boxes.  Fix = map raw class NAMES to the unified classes for those files (no heuristics).
Images, file names, fold assignment and all other projects are unchanged.
"""
import os, glob, yaml, shutil, collections
import numpy as np
B = r"<PROJECT_ROOT>"
R = B + r"\Revision_2026"
SRC = R + r"\data\deft_clean"
DST = R + r"\data\deft_v2"
NAME2ID = {'T-intersection': 0, 'four-way-intersection': 1, 'fourway-intersection': 1, 'stop': 2,
           'pedestrian-crossing': 3, 'pedestrian-sign': 3, 'car': 4, 'red': 5, 'green': 6, 'yellow': 7, 'slow': 8,
           'traffic-light': 9, 'traffc-light': 9}   # left-turn / right-turn are outside the unified label set
os.makedirs(DST + r"\images", exist_ok=True); os.makedirs(DST + r"\labels", exist_ok=True); os.makedirs(DST + r"\splits", exist_ok=True)

raw = {}
for d in ('deft-object-detection-3', 'deft-object-detection-2'):
    names = yaml.safe_load(open(f"{B}/{d}/data.yaml"))['names']
    for sp in ('train', 'valid', 'test'):
        for f in glob.glob(f"{B}/{d}/{sp}/labels/*.txt"):
            raw.setdefault(os.path.basename(f), (d, names, f))
changed = collections.Counter(); before = collections.Counter(); after = collections.Counter()
for f in os.listdir(SRC + r"\images"):
    dst_i = f"{DST}/images/{f}"
    if not os.path.exists(dst_i):
        try:
            os.link(f"{SRC}/images/{f}", dst_i)
        except OSError:
            shutil.copy2(f"{SRC}/images/{f}", dst_i)
    stem = f.rsplit('.', 1)[0]
    lines = open(f"{SRC}/labels/{stem}.txt").read()
    if f.startswith('deft-object-detection_') and f[len('deft-object-detection_'):].rsplit('.', 1)[0] + '.txt' in raw:
        d, names, rf = raw[f[len('deft-object-detection_'):].rsplit('.', 1)[0] + '.txt']
        out = []
        for l in open(rf):
            p = l.split()
            if len(p) == 5 and names[int(p[0])] in NAME2ID:
                out.append(f"{NAME2ID[names[int(p[0])]]} " + " ".join(p[1:]))
        for l in lines.splitlines():
            before[int(l.split()[0])] += 1
        for l in out:
            after[int(l.split()[0])] += 1
        lines = "\n".join(out) + ("\n" if out else "")
        changed['files_relabelled'] += 1
    open(f"{DST}/labels/{stem}.txt", 'w').write(lines)
print(dict(changed))
UN = ['3way', '4way', 'stop', 'pedx', 'car', 'red', 'green', 'yellow', 'slow', 'tlight']
print('relabelled project, box counts per class  before:', {UN[k]: before[k] for k in sorted(before)})
print('relabelled project, box counts per class  after :', {UN[k]: after[k] for k in sorted(after)})
# splits and yamls (same folds)
NAMES = ['3-way-intersection', '4-way-intersection', 'stop', 'pedestrian-crossing', 'car', 'red-light', 'green-light', 'yellow-light', 'slow', 'traffic-light']
for t in range(5):
    for nm in ('train', 'val', 'test'):
        lines = open(f"{SRC}/splits/fold{t}_{nm}.txt").read().replace('data/deft_clean', 'data/deft_v2')
        open(f"{DST}/splits/fold{t}_{nm}.txt", 'w').write(lines)
    y = {'path': DST.replace('\\', '/'), 'nc': 10, 'names': NAMES}
    for nm in ('train', 'val', 'test'):
        y[nm] = f"{DST}/splits/fold{t}_{nm}.txt".replace('\\', '/')
    yaml.safe_dump(y, open(f"{DST}/splits/fold{t}.yaml", 'w'), sort_keys=False)
print('done')
