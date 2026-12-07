"""Public real-world check of the proposal-refinement cascade on BDD100K traffic-light STATES (red / green / yellow).

Same method as cascade.py (stage 1 = plain 640 px detector, stage 2 = native-resolution crop detector trained on training
images only), applied unchanged to BDD100K.  Frames are 1280x720.
usage:  python cascade_bdd.py build            # crops for stage 2 from the BDD-TL training / validation images
        python cascade_bdd.py eval             # needs runs/bdd_s2/weights/best.pt and runs/bdd_y11n_640/weights/best.pt
"""
import os, sys, json, glob, random, collections, pickle
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("WANDB_DISABLED", "true")
import cascade as C
from ap_eval import evaluate
from predict_cache import predict_list, load_gts

R = C.R
B = R.replace(chr(92), "/") + "/data/bdd_tl"
OUT = R.replace(chr(92), "/") + "/data/stage2_bdd"
rng = random.Random(0)


def labels(p):
    lp = p.replace('/images/', '/labels/').replace('\\images\\', '\\labels\\').rsplit('.', 1)[0] + '.txt'
    return np.array([list(map(float, l.split())) for l in open(lp) if l.strip()]).reshape(-1, 5)


def build(reps=2):
    import yaml
    for split, rr in (('train', reps), ('val', 1)):
        files = sorted(g.replace(chr(92), '/') for g in glob.glob(f"{B}/{split}/images/*.jpg"))
        os.makedirs(f"{OUT}/{split}/images", exist_ok=True); os.makedirs(f"{OUT}/{split}/labels", exist_ok=True)
        cnt = collections.Counter()
        for p in files:
            img = cv2.imread(p)
            if img is None:
                continue
            H, W = img.shape[:2]
            L = labels(p)
            cen = [(x[1] * W, x[2] * H, x[3] * W, x[4] * H, 'pos') for x in L]
            if split == 'train':
                cen.append((rng.uniform(0.1, 0.9) * W, rng.uniform(0.05, 0.6) * H, 20, 40, 'neg'))
            stem = os.path.basename(p).rsplit('.', 1)[0]
            for k, (cx, cy, w, h, kind) in enumerate(cen):
                for r in range(rr if kind == 'pos' else 1):
                    jit = 0.12 if (split == 'train' and r > 0) else 0.0
                    ccx = cx + rng.uniform(-jit, jit) * max(w, h) * 1.5
                    ccy = cy + rng.uniform(-jit, jit) * max(w, h) * 1.5
                    sc = 1.0 + (rng.uniform(-0.25, 0.25) if (split == 'train' and r > 0) else 0.0)
                    side = C.side_for(w, h) * sc
                    crop, (x0, y0, s) = C.crop_square(img, ccx, ccy, side)
                    lab = []
                    for x in L:
                        bx, by, bw, bh = x[1] * W, x[2] * H, x[3] * W, x[4] * H
                        if not (x0 <= bx <= x0 + s and y0 <= by <= y0 + s):
                            continue
                        x1, y1, x2, y2 = max(bx - bw / 2, x0), max(by - bh / 2, y0), min(bx + bw / 2, x0 + s), min(by + bh / 2, y0 + s)
                        if x2 - x1 < 2 or y2 - y1 < 2:
                            continue
                        lab.append(f"{int(x[0])} {((x1+x2)/2-x0)/s:.6f} {((y1+y2)/2-y0)/s:.6f} {(x2-x1)/s:.6f} {(y2-y1)/s:.6f}")
                    name = f"{stem}_{k}_{r}"
                    cv2.imwrite(f"{OUT}/{split}/images/{name}.jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    open(f"{OUT}/{split}/labels/{name}.txt", 'w').write("\n".join(lab) + ("\n" if lab else ""))
                    cnt[split] += 1
        print(split, dict(cnt), flush=True)
    y = {'path': OUT.replace('\\', '/'), 'train': 'train/images', 'val': 'val/images', 'test': 'val/images', 'nc': 3,
         'names': ['red-light', 'green-light', 'yellow-light']}
    yaml.safe_dump(y, open(f"{OUT}/stage2.yaml", 'w'), sort_keys=False)


def run_cascade_bdd(s1, s2, files, beta=0.5, topk=40, s1_conf=0.02):
    from ultralytics import YOLO
    m2 = YOLO(s2)
    out1 = predict_list(s1, files, 640, conf=s1_conf, iou=0.6, multi_label=False)   # validator-equivalent preprocessing
    out = {}
    for p in files:
        img = cv2.imread(p); H, W = img.shape[:2]
        pc, pf, pb = out1[p]
        sel = np.argsort(-pf)[:topk]
        crops, meta = [], []
        for k in sel:
            cx, cy, w, h = pb[k][0] * W, pb[k][1] * H, pb[k][2] * W, pb[k][3] * H
            crop, (x0, y0, s) = C.crop_square(img, cx, cy, C.side_for(w, h))
            crops.append(crop); meta.append((x0, y0, s, float(pf[k])))
        cl, cf, bx = [], [], []
        if crops:
            for (x0, y0, s, c1), r2 in zip(meta, m2.predict(crops, imgsz=C.CROP, conf=0.01, iou=0.6, verbose=False)):
                b = r2.boxes
                for c, f, xy in zip(b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy(), b.xywhn.cpu().numpy()):
                    cl.append(int(c)); cf.append(float(f) * (c1 ** beta))
                    bx.append([(x0 + xy[0] * s) / W, (y0 + xy[1] * s) / H, xy[2] * s / W, xy[3] * s / H])
        if cl:
            ca, fa, ba = np.array(cl), np.array(cf), np.array(bx)
            keep = []
            for c in (0, 1, 2):
                idx = np.where(ca == c)[0]
                if len(idx):
                    keep += [idx[i] for i in C.nms_class(ba[idx], fa[idx], 0.5)]
            keep = np.array(keep, int)
            out[p] = (ca[keep], fa[keep], ba[keep])
        else:
            out[p] = (np.zeros(0, int), np.zeros(0), np.zeros((0, 4)))
    return out1, out


def evaluate_all():
    s1 = f"{R}/runs/{os.environ.get('BDD_S1', 'bdd_y11n_640')}/weights/best.pt"
    s2 = f"{R}/runs/{os.environ.get('BDD_S2', 'bdd_s2')}/weights/best.pt"
    suf = os.environ.get('BDD_SUFFIX', '')
    print('weights', s1, s2, 'suffix', suf, flush=True)
    vf = sorted(g.replace(chr(92), '/') for g in glob.glob(f"{B}/val/images/*.jpg")); tf = sorted(g.replace(chr(92), '/') for g in glob.glob(f"{B}/test/images/*.jpg"))
    vgt, tgt = load_gts(vf), load_gts(tf)
    best_b, best_v = None, -1
    for b in (0.0, 0.5, 1.0):
        _, vp = run_cascade_bdd(s1, s2, vf, beta=b)
        v = float(np.mean([evaluate(vp, vgt, [0, 1, 2])[c]['AP50'] for c in (0, 1, 2)]))
        print('val beta', b, round(v, 4), flush=True)
        if v > best_v:
            best_b, best_v = b, v
    base = predict_list(s1, tf)
    _, cp = run_cascade_bdd(s1, s2, tf, beta=best_b)
    pickle.dump({'base': base, 'cascade': cp, 'beta': best_b}, open(f"{R}/results/preds_bdd_test{suf}.pkl", 'wb'))
    res = {'beta': best_b, 'baseline': evaluate(base, tgt, [0, 1, 2]), 'cascade': evaluate(cp, tgt, [0, 1, 2]), 'n_test_images': len(tf)}
    for k in ('baseline', 'cascade'):
        res[k + '_mean_AP50'] = float(np.mean([res[k][c]['AP50'] for c in (0, 1, 2)]))
        res[k + '_mean_AP50_95'] = float(np.mean([res[k][c]['AP50_95'] for c in (0, 1, 2)]))
    json.dump(res, open(f"{R}/results/bdd_cascade{suf}.json", 'w'), indent=1)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if 'mean' in k or k == 'beta'})
    for c, n in enumerate(('red', 'green', 'yellow')):
        print(n, 'baseline %.3f -> cascade %.3f' % (res['baseline'][c]['AP50'], res['cascade'][c]['AP50']))


if __name__ == '__main__':
    {'build': build, 'eval': evaluate_all}[sys.argv[1]]()
