"""Build a public-dataset traffic-light-STATE benchmark from BDD100K (red / green / yellow).
Uses the original BDD100K JSON labels (trafficLightColor attribute); images are hard-linked (no copy).
"""
import os, json, random, shutil, collections
import numpy as np
R = r"<PROJECT_ROOT>\Revision_2026"
B = r"<PROJECT_ROOT>\Datasets_Raw"
LAB = B + r"\bdd100k_labels_release\bdd100k\labels"
IMG = B + r"\bdd100k\images\100k"
OUT = R + r"\data\bdd_tl"
CLS = {'red': 0, 'green': 1, 'yellow': 2}
W, H = 1280, 720
N_TRAIN, N_VAL, N_TEST = 8000, 1500, 1500
rng = random.Random(0)


def convert(js, split_dir, n, tag):
    data = json.load(open(js))
    cand = []
    for d in data:
        tl = [l for l in d.get('labels', []) if l['category'] == 'traffic light' and 'box2d' in l
              and l['attributes'].get('trafficLightColor') in CLS]
        if tl:
            cand.append((d['name'], tl))
    rng.shuffle(cand)
    cand = cand[:n]
    os.makedirs(f"{OUT}/{tag}/images", exist_ok=True)
    os.makedirs(f"{OUT}/{tag}/labels", exist_ok=True)
    cnt = collections.Counter()
    for name, tl in cand:
        src = None
        for sub in ('', '/trainA', '/trainB', '/testA', '/testB'):
            cand_p = f"{IMG}/{split_dir}{sub}/{name}"
            if os.path.exists(cand_p):
                src = cand_p
                break
        if src is None:
            continue
        dst = f"{OUT}/{tag}/images/{name}"
        if not os.path.exists(dst):
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        with open(f"{OUT}/{tag}/labels/{name.rsplit('.', 1)[0]}.txt", 'w') as fh:
            for l in tl:
                b = l['box2d']
                x0, y0, x1, y1 = b['x1'], b['y1'], b['x2'], b['y2']
                if x1 - x0 < 1 or y1 - y0 < 1:
                    continue
                c = CLS[l['attributes']['trafficLightColor']]
                cnt[c] += 1
                fh.write(f"{c} {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} {(x1-x0)/W:.6f} {(y1-y0)/H:.6f}\n")
    print(tag, len(cand), 'images', dict(cnt))
    return cand


if __name__ == '__main__':
    import yaml
    tr = convert(LAB + r"\bdd100k_labels_images_train.json", 'train', N_TRAIN, 'train')
    # split original BDD val into val/test halves by image
    vv = convert(LAB + r"\bdd100k_labels_images_val.json", 'val', N_VAL + N_TEST, 'val_all')
    # carve test from val_all
    os.makedirs(f"{OUT}/val/images", exist_ok=True); os.makedirs(f"{OUT}/val/labels", exist_ok=True)
    os.makedirs(f"{OUT}/test/images", exist_ok=True); os.makedirs(f"{OUT}/test/labels", exist_ok=True)
    names = [n for n, _ in vv]
    for i, n in enumerate(names):
        t = 'test' if i >= N_VAL else 'val'
        stem = n.rsplit('.', 1)[0]
        for kind, ext in (('images', ''), ('labels', '')):
            pass
        src_i, src_l = f"{OUT}/val_all/images/{n}", f"{OUT}/val_all/labels/{stem}.txt"
        if not os.path.exists(src_l):
            continue
        for s, d in ((src_i, f"{OUT}/{t}/images/{n}"), (src_l, f"{OUT}/{t}/labels/{stem}.txt")):
            if not os.path.exists(d):
                try:
                    os.link(s, d)
                except OSError:
                    shutil.copy2(s, d)
    y = {'path': OUT.replace('\\', '/'), 'train': 'train/images', 'val': 'val/images', 'test': 'test/images',
         'nc': 3, 'names': ['red-light', 'green-light', 'yellow-light']}
    yaml.safe_dump(y, open(OUT + r"\bdd_tl.yaml", 'w'), sort_keys=False)
    print('done')
