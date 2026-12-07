"""Convert the Bosch Small Traffic Lights Dataset (BSTLD) to YOLO format with hard links (no copy of the PNG files).
Classes (as in the BSTLD literature): 0 red (stop), 1 green (go), 2 yellow (warning), 3 off.  Arrow variants map to their colour
(RedLeft -> red, GreenStraight -> green, ...).  All boxes are kept, including occluded ones, as in the official test annotations.
Validation = two complete training drives held out (no frame of a validation drive is in training):
2015-10-05-11-26-32 and 2015-10-05-10-52-01.  Test = the official 8334 test frames (different drives).
Output: data/bstld/{train,val,test}/{images,labels} and data/bstld/bstld.yaml
"""
import os, sys, yaml, collections
R = "<PROJECT_ROOT>/Revision_2026/data/"
EX = R + "bstld_ex/"
OUT = R + "bstld/"
VAL_BAGS = ('2015-10-05-11-26-32_bag', '2015-10-05-10-52-01_bag')
CLS = {'red': 0, 'green': 1, 'yellow': 2, 'off': 3}


def cname(label):
    l = label.lower()
    for k in ('red', 'green', 'yellow'):
        if l.startswith(k):
            return k
    return 'off'


def write(split, name, src, boxes):
    os.makedirs(f"{OUT}{split}/images", exist_ok=True); os.makedirs(f"{OUT}{split}/labels", exist_ok=True)
    dst = f"{OUT}{split}/images/{name}.png"
    if not os.path.exists(dst):
        os.link(src, dst)
    W, H = 1280.0, 720.0
    lines = []
    for b in boxes:
        x1, x2 = max(0.0, min(b['x_min'], b['x_max'])), min(W, max(b['x_min'], b['x_max']))
        y1, y2 = max(0.0, min(b['y_min'], b['y_max'])), min(H, max(b['y_min'], b['y_max']))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(f"{CLS[cname(b['label'])]} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
    open(f"{OUT}{split}/labels/{name}.txt", 'w').write("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


cnt = collections.Counter(); nbox = collections.Counter()
ytr = yaml.safe_load(open(EX + 'train/dataset_train_rgb/train.yaml'))
for e in ytr:
    parts = e['path'].split('/')
    bag, fid = parts[-2], parts[-1]
    src = EX + 'train/dataset_train_rgb/rgb/train/' + bag + '/' + fid
    assert os.path.exists(src), src
    split = 'val' if bag in VAL_BAGS else 'train'
    nbox[split] += write(split, f"{bag}__{fid[:-4]}", src, e['boxes']); cnt[split] += 1
yte = yaml.safe_load(open(EX + 'test/dataset_test_rgb/test.yaml'))
seen = set()
for e in yte:
    fid = e['path'].split('/')[-1]
    assert fid not in seen, fid
    seen.add(fid)
    src = EX + 'test/dataset_test_rgb/rgb/test/' + fid
    assert os.path.exists(src), src
    nbox['test'] += write('test', fid[:-4], src, e['boxes']); cnt['test'] += 1
print('images', dict(cnt), 'boxes', dict(nbox))
yaml.safe_dump({'path': OUT.rstrip('/'), 'train': 'train/images', 'val': 'val/images', 'test': 'test/images', 'nc': 4,
                'names': ['red', 'green', 'yellow', 'off']}, open(OUT + 'bstld.yaml', 'w'), sort_keys=False)
