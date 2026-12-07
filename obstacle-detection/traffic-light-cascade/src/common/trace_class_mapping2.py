"""For project deft-object-detection: for every RAW box, which merged class (if any) does the same box carry?"""
import os, glob, yaml, collections
import numpy as np
B = r"<PROJECT_ROOT>"
MERGED = B + r"\DEFT_OD_Dataset_05_03"
UN = ['3way', '4way', 'stop', 'pedx', 'car', 'red', 'green', 'yellow', 'slow', 'tlight']
merged = {}
for sp in ('train', 'val', 'test'):
    for f in glob.glob(f"{MERGED}/{sp}/labels/deft-object-detection_*.txt"):
        merged[os.path.basename(f)[len('deft-object-detection_'):]] = f
print('merged files of project:', len(merged))
for d in ('deft-object-detection-2', 'deft-object-detection-3'):
    names = yaml.safe_load(open(f"{B}/{d}/data.yaml"))['names']
    tab = collections.defaultdict(collections.Counter)
    nofile = 0
    for sp in ('train', 'valid', 'test'):
        for rf in glob.glob(f"{B}/{d}/{sp}/labels/*.txt"):
            bn = os.path.basename(rf)
            if bn not in merged:
                nofile += 1
                continue
            mer = [list(map(float, l.split()[1:])) + [int(l.split()[0])] for l in open(merged[bn]) if len(l.split()) == 5]
            for l in open(rf):
                p = l.split()
                if len(p) != 5:
                    continue
                v = np.array(list(map(float, p[1:])))
                hit = [UN[m[4]] for m in mer if np.allclose(v, m[:4], atol=2e-3)]
                tab[names[int(p[0])]][hit[0] if hit else 'NO_MERGED_BOX'] += 1
    print(f"== {d}: raw files with no merged twin: {nofile}")
    for rn, c in tab.items():
        print(f"  {rn:24s} ->", dict(c))
