"""DEFT-v3 = DEFT-v2 minus LED boxes that were found, by visual inspection, not to contain an LED (second label audit).

Candidates: LED boxes of the out of fold evaluation of the two stage detector without any LED detection (IoU >= 0.1, conf >= 0.05); 29 boxes
(EffDet/results/label_candidates.json, EffDet/figures/all_misses.png).  After inspection of the contact sheet the boxes #1, #2, #23 and #28 were
KEPT (real lamps: unlit lamp or a lit lamp the detector confused with a neighbour); the other 25 lie on door posters, walls, floor or a stop sign
and are REMOVED.  Only removals are made, nothing is added or moved.  For a source frame whose flagged boxes cover all LED boxes of that class,
the same class is removed from every augmented copy of that frame.  Images, splits and folds are unchanged.
usage: python build_deft_v3.py"""
import os, re, json, shutil, collections
import numpy as np
import yaml
R = r"<PROJECT_ROOT>\Revision_2026"
SRC, DST = R + r"\data\deft_v2", R + r"\data\deft_v3"
KEEP = {1, 2, 23, 28}
cand = json.load(open(R + r"\EffDet\results\label_candidates.json"))
os.makedirs(DST + r"\images", exist_ok=True); os.makedirs(DST + r"\labels", exist_ok=True); os.makedirs(DST + r"\splits", exist_ok=True)
for f in os.listdir(SRC + r"\images"):
    d = f"{DST}/images/{f}"
    if not os.path.exists(d):
        try:
            os.link(f"{SRC}/images/{f}", d)
        except OSError:
            shutil.copy2(f"{SRC}/images/{f}", d)
labels = {f[:-4]: open(f"{SRC}/labels/{f}").read().splitlines() for f in os.listdir(SRC + r"\labels") if f.endswith('.txt')}
key = lambda stem: re.match(r'(.*_left_image_\d+)_png', stem).group(1) if re.match(r'(.*_left_image_\d+)_png', stem) else stem
copies = collections.defaultdict(list)
for stem in labels:
    copies[key(stem)].append(stem)
remove = [c for c in cand if c['n'] not in KEEP]
log = collections.Counter()
by_frame = collections.defaultdict(list)
for c in remove:
    by_frame[(c['image'], c['cls'])].append(c['box'])
for (img, cls), boxes in by_frame.items():
    stem = os.path.basename(img)[:-4]
    cur = labels[stem]
    same_cls = [l for l in cur if int(l.split()[0]) == cls]
    def hit(l):
        v = np.array(l.split()[1:], float)
        return any(np.allclose(v, b, atol=1e-6) for b in boxes)
    n_hit = sum(hit(l) for l in same_cls)
    labels[stem] = [l for l in cur if not (int(l.split()[0]) == cls and hit(l))]
    log['removed_unique_copy'] += n_hit
    if n_hit == len(same_cls):                       # every box of this class in the frame is bogus: remove from all copies
        for other in copies[key(stem)]:
            if other == stem:
                continue
            before = len(labels[other])
            labels[other] = [l for l in labels[other] if int(l.split()[0]) != cls]
            log['removed_other_copies'] += before - len(labels[other])
        log['frames_fully_removed_for_class'] += 1
for stem, ls in labels.items():
    open(f"{DST}/labels/{stem}.txt", 'w').write("\n".join(ls) + ("\n" if ls else ""))
NAMES = yaml.safe_load(open(f"{SRC}/splits/fold0.yaml"))['names']
for t in range(5):
    for nm in ('train', 'val', 'test'):
        open(f"{DST}/splits/fold{t}_{nm}.txt", 'w').write(open(f"{SRC}/splits/fold{t}_{nm}.txt").read().replace('data/deft_v2', 'data/deft_v3'))
    y = {'path': DST.replace('\\', '/'), 'nc': 10, 'names': NAMES}
    for nm in ('train', 'val', 'test'):
        y[nm] = f"{DST}/splits/fold{t}_{nm}.txt".replace('\\', '/')
    yaml.safe_dump(y, open(f"{DST}/splits/fold{t}.yaml", 'w'), sort_keys=False)
for f in ('all_frames.txt', 'fold_assignment.json'):
    if os.path.exists(f"{SRC}/splits/{f}"):
        t = open(f"{SRC}/splits/{f}").read().replace('data/deft_v2', 'data/deft_v3')
        open(f"{DST}/splits/{f}", 'w').write(t)
print(dict(log), 'boxes flagged for removal:', len(remove))
cnt = collections.Counter(); cnt3 = collections.Counter()
for stem, ls in labels.items():
    for l in ls:
        cnt3[int(l.split()[0])] += 1
for stem in labels:
    for l in open(f"{SRC}/labels/{stem}.txt").read().splitlines():
        cnt[int(l.split()[0])] += 1
print('LED label counts over all image files, v2 -> v3:', {c: (cnt[c], cnt3[c]) for c in (5, 6, 7)})
