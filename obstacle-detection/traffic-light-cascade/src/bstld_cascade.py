"""Coarse to fine two stage detector on BSTLD (native frames 1280 x 720).

  build SCALE MIN_SIDE TAG                          stage 2 training crops from the training drives -> data/bstld_s2_<TAG>/ (4 classes: red green yellow off)
  eval  S1_RUN S1_IMGSZ S2_RUN TAG SCALE MIN_SIDE   run both stages on val and test, sweep the compute knobs, write EffDet/results/bstld_cascade_<TAG>.json

Stage 1 = a plain detector on the downscaled frame (proposals, conf 0.02, class agnostic NMS).  Stage 2 = a second small detector on a native
resolution square crop around each proposal (side = max(scale * longest side of the proposal, min_side), resized to 160 x 160).
Final score = s2 * s1**beta.  Stage 2 is run once for the maximum proposal budget; smaller budgets (top K proposals, minimum stage 1 score)
are obtained by filtering, which gives the accuracy versus compute curve without recomputation.
"""
import os, sys, json, glob, pickle, time, random
import numpy as np
import cv2
R = "<PROJECT_ROOT>/Revision_2026"
sys.path.insert(0, R + "/code")
sys.path.insert(0, R + "/EffDet/code")
os.environ.setdefault("WANDB_DISABLED", "true")
import cascade as C
from bstld_predict import score
from predict_cache import predict_list
W0, H0, CROP = 1280, 720, 160
C.CROP = CROP
rng = random.Random(0)


def read_lab(p):
    lp = p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
    return np.array([list(map(float, l.split())) for l in open(lp) if l.strip()]).reshape(-1, 5)


def build(scale, min_side, tag, reps=4):
    out = f"{R}/data/bstld_s2_{tag}"
    side_for = lambda w, h: max(scale * max(w, h), min_side)
    for split in ('train', 'val'):
        os.makedirs(f"{out}/{split}/images", exist_ok=True)
        os.makedirs(f"{out}/{split}/labels", exist_ok=True)
        files = sorted(q.replace(chr(92), "/") for q in glob.glob(f"{R}/data/bstld/{split}/images/*.png"))
        n = 0
        for p in files:
            stem = os.path.basename(p)[:-4]
            img = cv2.imread(p)
            H, W = img.shape[:2]
            L = read_lab(p)
            cen = [(x[1] * W, x[2] * H, x[3] * W, x[4] * H, 'pos') for x in L]
            cen.append((rng.uniform(0.05, 0.95) * W, rng.uniform(0.05, 0.6) * H, 12, 28, 'neg'))
            if split == 'train':
                cen.append((rng.uniform(0.05, 0.95) * W, rng.uniform(0.05, 0.6) * H, 12, 28, 'neg'))
            for k, (cx, cy, w, h, kind) in enumerate(cen):
                for r in range(reps if (kind == 'pos' and split == 'train') else 1):
                    jit = 0.12 if (split == 'train' and r > 0) else 0.0
                    ccx = cx + rng.uniform(-jit, jit) * max(w, h) * 1.5
                    ccy = cy + rng.uniform(-jit, jit) * max(w, h) * 1.5
                    sc = 1.0 + (rng.uniform(-0.25, 0.25) if (split == 'train' and r > 0) else 0.0)
                    crop, (x0, y0, s) = C.crop_square(img, ccx, ccy, side_for(w, h) * sc)
                    lab = []
                    for x in L:
                        bx, by, bw, bh = x[1] * W, x[2] * H, x[3] * W, x[4] * H
                        if not (x0 <= bx <= x0 + s and y0 <= by <= y0 + s):
                            continue
                        x1, y1 = max(bx - bw / 2, x0), max(by - bh / 2, y0)
                        x2, y2 = min(bx + bw / 2, x0 + s), min(by + bh / 2, y0 + s)
                        if x2 - x1 < 1.5 or y2 - y1 < 1.5:
                            continue
                        lab.append(f"{int(x[0])} {((x1+x2)/2-x0)/s:.6f} {((y1+y2)/2-y0)/s:.6f} {(x2-x1)/s:.6f} {(y2-y1)/s:.6f}")
                    name = f"{stem}_{k}_{r}"
                    cv2.imwrite(f"{out}/{split}/images/{name}.jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    open(f"{out}/{split}/labels/{name}.txt", 'w').write("\n".join(lab) + ("\n" if lab else ""))
                    n += 1
        print(split, n, 'crops', flush=True)
    import yaml
    yaml.safe_dump({'path': out, 'train': 'train/images', 'val': 'val/images', 'test': 'val/images', 'nc': 4,
                    'names': ['red', 'green', 'yellow', 'off']}, open(f"{out}/stage2.yaml", 'w'), sort_keys=False)


def stage2_all(files, s1, m2, scale, min_side, kmax=40):
    """per frame: list over the proposals of (rank, s1 score, class ids, s2 conf, boxes xywhn in the frame)."""
    side_for = lambda w, h: max(scale * max(w, h), min_side)
    cache, t_s2 = {}, 0.0
    for p in files:
        img = cv2.imread(p)
        H, W = img.shape[:2]
        pc, pf, pb = s1[p]
        sel = np.argsort(-pf)[:kmax]
        crops, meta = [], []
        for rank, k in enumerate(sel):
            cx, cy, w, h = pb[k][0] * W, pb[k][1] * H, pb[k][2] * W, pb[k][3] * H
            crop, (x0, y0, s) = C.crop_square(img, cx, cy, side_for(w, h))
            crops.append(crop)
            meta.append((rank, float(pf[k]), x0, y0, s))
        rows = []
        if crops:
            t0 = time.time()
            res = m2.predict(crops, imgsz=CROP, conf=0.01, iou=0.6, verbose=False)
            t_s2 += time.time() - t0
            for (rank, c1, x0, y0, s), r in zip(meta, res):
                b = r.boxes
                xy = b.xywhn.cpu().numpy()
                bb = np.stack([(x0 + xy[:, 0] * s) / W, (y0 + xy[:, 1] * s) / H, xy[:, 2] * s / W, xy[:, 3] * s / H], 1) if len(xy) else np.zeros((0, 4))
                rows.append((rank, c1, b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy(), bb))
        cache[p] = rows
    return cache


def assemble(cache, topk, t1, beta):
    out, ncr = {}, []
    for p, rows in cache.items():
        cl, cf, bx, n = [], [], [], 0
        for rank, c1, c, f, b in rows:
            if rank >= topk or c1 < t1:
                continue
            n += 1
            cl.append(c)
            cf.append(f * c1 ** beta)
            bx.append(b)
        ncr.append(n)
        if cl and sum(len(x) for x in cl):
            ca, fa, ba = np.concatenate(cl), np.concatenate(cf), np.concatenate(bx)
            keep = []
            for c in range(4):
                idx = np.where(ca == c)[0]
                if len(idx):
                    keep += [idx[i] for i in C.nms_class(ba[idx], fa[idx], 0.5)]
            keep = np.array(keep, int)
            out[p] = (ca[keep], fa[keep], ba[keep])
        else:
            out[p] = (np.zeros(0, int), np.zeros(0), np.zeros((0, 4)))
    return out, float(np.mean(ncr))


def get_s1(run, imgsz, split, files):
    pth = f"{R}/results/bstld_s1cache_{run}_{split}.pkl"
    if os.path.exists(pth):
        return pickle.load(open(pth, 'rb'))
    s1 = predict_list(f"{R}/runs/{run}/weights/best.pt", files, imgsz, conf=0.02, iou=0.6, multi_label=False, batch=8)
    pickle.dump(s1, open(pth, 'wb'))
    return s1


def evaluate_cascade(s1run, imgsz, s2run, tag, scale, min_side):
    from ultralytics import YOLO
    m2 = YOLO(f"{R}/runs/{s2run}/weights/best.pt")
    res = {'s1': s1run, 's2': s2run, 'scale': scale, 'min_side': min_side}
    best_beta = 0.5
    for split in ('val', 'test'):
        files = sorted(q.replace(chr(92), "/") for q in glob.glob(f"{R}/data/bstld/{split}/images/*.png"))
        s1 = get_s1(s1run, imgsz, split, files)
        t0 = time.time()
        cache = stage2_all(files, s1, m2, scale, min_side)
        print(split, 'stage 2 done', round(time.time() - t0), 's', flush=True)
        pickle.dump(cache, open(f"{R}/results/bstld_s2cache_{tag}_{split}.pkl", 'wb'))
        if split == 'val':      # the scoring exponent is chosen on the validation drives only
            sc = {}
            for beta in (0.0, 0.5, 1.0):
                pr, nc = assemble(cache, 40, 0.02, beta)
                sc[beta] = score(pr, files)['mAP50_3states']
            best_beta = max(sc, key=sc.get)
            res['beta_val'] = {str(k): v for k, v in sc.items()}
            res['beta'] = best_beta
            print('val beta', sc, '->', best_beta, flush=True)
        res[split] = {}
        for topk in (1, 2, 3, 5, 8, 12, 20, 40):
            for t1 in (0.02, 0.05, 0.10, 0.25):
                pr, nc = assemble(cache, topk, t1, best_beta)
                s = score(pr, files)
                s['mean_crops'] = nc
                res[split][f"k{topk}_t{t1}"] = s
            r0 = res[split][f"k{topk}_t0.02"]
            print(split, 'topk', topk, 'mAP50 3 states %.3f (t1 0.02), mean crops %.2f' % (r0['mAP50_3states'], r0['mean_crops']), flush=True)
        json.dump(res, open(f"{R}/EffDet/results/bstld_cascade_{tag}.json", 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'build':
        build(float(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    elif sys.argv[1] == 'eval':
        evaluate_cascade(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], float(sys.argv[6]), int(sys.argv[7]))
