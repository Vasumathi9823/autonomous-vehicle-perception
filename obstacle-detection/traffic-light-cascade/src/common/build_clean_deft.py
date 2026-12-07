"""Build a leakage-free, group-wise 5-fold version of the DEFT dataset.

Reads the ORIGINAL annotations in DEFT_OD_Dataset_05_03 (never modified) and writes copies under
Revision_2026/data/deft_clean. Rules:
  * every Roboflow augmentation copy of one source frame belongs to one group
  * frames are grouped into temporal blocks (BLOCK consecutive frame indices of one recording)
    so that near-identical neighbouring frames never straddle splits
  * validation / test folds keep one image per source frame (no augmented duplicates)
  * polygons (car) are converted to their enclosing axis-aligned box
"""
import os, re, json, shutil, random, collections
import numpy as np

ROOT = r"<PROJECT_ROOT>"
SRC = os.path.join(ROOT, "DEFT_OD_Dataset_05_03")
OUT = os.path.join(ROOT, "Revision_2026", "data", "deft_clean")
BLOCK = 20
K = 5
SEED = 0
NAMES = ['3-way-intersection', '4-way-intersection', 'stop', 'pedestrian-crossing', 'car',
         'red-light', 'green-light', 'yellow-light', 'slow', 'traffic-light']

pat_a = re.compile(r'^(deft-hd-images|deft-object-detection|detf-traffic-sign-detection)_left_image_(\d+)_png\.rf\.')
pat_q = re.compile(r'^qcar_class_training_frame_(\d+)_')


def parse(fn):
    m = pat_a.match(fn)
    if m:
        return m.group(1), int(m.group(2))
    m = pat_q.match(fn)
    if m:
        return 'qcar', int(m.group(1))
    return 'other', abs(hash(fn)) % 10**6


def read_boxes(path):
    out = []
    for line in open(path):
        p = line.split()
        if not p:
            continue
        c = int(p[0])
        v = list(map(float, p[1:]))
        if len(v) == 4:
            out.append((c, *v))
        else:
            xs, ys = np.array(v[0::2]), np.array(v[1::2])
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            out.append((c, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
    return out


def main():
    os.makedirs(OUT + r"\images", exist_ok=True)
    os.makedirs(OUT + r"\labels", exist_ok=True)
    frames = collections.defaultdict(list)   # (proj, idx) -> [filenames]
    meta = {}
    for sp in ['train', 'val', 'test']:
        for f in sorted(os.listdir(f"{SRC}/{sp}/images")):
            proj, idx = parse(f)
            frames[(proj, idx)].append((sp, f))
    # copy images and converted labels (one canonical copy per file)
    n = 0
    for key, lst in frames.items():
        for sp, f in lst:
            stem = f.rsplit('.', 1)[0]
            dst_i = f"{OUT}/images/{f}"
            if not os.path.exists(dst_i):
                shutil.copy2(f"{SRC}/{sp}/images/{f}", dst_i)
            boxes = read_boxes(f"{SRC}/{sp}/labels/{stem}.txt")
            with open(f"{OUT}/labels/{stem}.txt", 'w') as fh:
                for c, x, y, w, h in boxes:
                    fh.write(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n")
            meta[f] = dict(proj=key[0], idx=key[1], orig_split=sp, n=len(boxes),
                           cls=collections.Counter(b[0] for b in boxes))
            n += 1
    print('files copied/converted:', n)

    # groups = temporal blocks
    groups = collections.defaultdict(list)
    for f, m in meta.items():
        groups[(m['proj'], m['idx'] // BLOCK)].append(f)
    gkeys = sorted(groups)
    print('frames:', len(frames), 'groups:', len(gkeys))

    # class-balanced greedy group -> fold assignment
    rng = random.Random(SEED)
    def gvec(g):
        v = np.zeros(10)
        # count instances once per source frame (use first copy)
        seen = set()
        for f in groups[g]:
            key = (meta[f]['proj'], meta[f]['idx'])
            if key in seen:
                continue
            seen.add(key)
            for c, k in meta[f]['cls'].items():
                v[c] += k
        return v
    vecs = {g: gvec(g) for g in gkeys}
    total = sum(vecs.values())
    weights = 1.0 / np.maximum(total, 1)
    order = sorted(gkeys, key=lambda g: (-(vecs[g] * weights).sum() * (1 + 0.001 * rng.random())))
    fold_load = [np.zeros(10) for _ in range(K)]
    fold_frames = [0] * K
    assign = {}
    for g in order:
        best, bs = None, 1e9
        for k in range(K):
            new = fold_load[k] + vecs[g]
            score = ((new * weights) ** 2).sum() + 1e-3 * (fold_frames[k] + len(groups[g]))
            if score < bs:
                bs, best = score, k
        assign[g] = best
        fold_load[best] += vecs[g]
        fold_frames[best] += len(groups[g])
    for k in range(K):
        print(f'fold {k}: frames {fold_frames[k]:5d} | instances', dict(zip(['3way', '4way', 'stop', 'pedx', 'car', 'red', 'green', 'yellow', 'slow', 'tl'], fold_load[k].astype(int))))

    # one image per source frame for evaluation folds (deterministic choice)
    keep_eval = {}
    for g, k in assign.items():
        bykey = collections.defaultdict(list)
        for f in groups[g]:
            bykey[(meta[f]['proj'], meta[f]['idx'])].append(f)
        for key, fl in bykey.items():
            keep_eval[key] = sorted(fl)[0]

    os.makedirs(OUT + r"\splits", exist_ok=True)
    fold_of_file = {f: assign[(meta[f]['proj'], meta[f]['idx'] // BLOCK)] for f in meta}
    info = {'block': BLOCK, 'K': K, 'seed': SEED, 'fold_of_file': fold_of_file}
    json.dump(info, open(OUT + r"\splits\fold_assignment.json", 'w'))
    for t in range(K):
        v = (t + 1) % K
        train = [f for f in meta if fold_of_file[f] not in (t, v)]
        val = [keep_eval[(meta[f]['proj'], meta[f]['idx'])] for f in {keep_eval[(meta[x]['proj'], meta[x]['idx'])] for x in meta if fold_of_file[x] == v}]
        test = sorted({keep_eval[(meta[x]['proj'], meta[x]['idx'])] for x in meta if fold_of_file[x] == t})
        val = sorted(set(val))
        for name, lst in (('train', train), ('val', val), ('test', test)):
            with open(f"{OUT}/splits/fold{t}_{name}.txt", 'w') as fh:
                for f in sorted(lst):
                    fh.write(f"{OUT}/images/{f}\n".replace('\\', '/'))
        y = {'path': OUT.replace('\\', '/'), 'train': f"{OUT}/splits/fold{t}_train.txt".replace('\\', '/'),
             'val': f"{OUT}/splits/fold{t}_val.txt".replace('\\', '/'),
             'test': f"{OUT}/splits/fold{t}_test.txt".replace('\\', '/'),
             'nc': 10, 'names': NAMES}
        import yaml
        yaml.safe_dump(y, open(f"{OUT}/splits/fold{t}.yaml", 'w'), sort_keys=False)
        print(f'fold{t}: train {len(train)} val {len(val)} test {len(test)}')


if __name__ == '__main__':
    main()
