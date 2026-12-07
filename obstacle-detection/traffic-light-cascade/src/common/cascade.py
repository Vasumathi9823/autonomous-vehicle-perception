"""Proposal-refinement cascade for tiny traffic-light states.

Stage 1: the plain detector (full frame, 640 px) supplies proposals (classes red/green/yellow/traffic-light, low confidence).
Stage 2: a second detector, trained ONLY on the training frames of the same fold, looks again at a native-resolution
         square crop around every proposal and detects the LED state inside it.
The final LED detections are the stage-2 boxes mapped back to the full frame; score = s2_conf * s1_conf**beta.
No hand-tuned geometry: crop sizes follow the proposal, jitter ranges are the stage-1 localisation scatter.
"""
import os, sys, json, re, random, argparse, collections, shutil
import numpy as np
import cv2
os.environ.setdefault("WANDB_DISABLED", "true")
R = r"<PROJECT_ROOT>\Revision_2026"
D = R + r"\data\deft_v2"
LED = (5, 6, 7)
LEDMAP = {5: 0, 6: 1, 7: 2}
CROP = 160            # stage-2 input side (px)
SCALE = 1.6           # crop side = SCALE * max(w, h) of the proposal ...
MIN_SIDE = 64         # ... but at least this many native pixels
rng = random.Random(0)


def crop_square(img, cx, cy, side):
    """native-resolution square crop (pixel units) resized to CROP x CROP; returns crop, (x0, y0, side)."""
    H, W = img.shape[:2]
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = max(int(round(side)), 4)
    patch = np.full((s, s, 3), 114, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return cv2.resize(patch, (CROP, CROP), interpolation=cv2.INTER_AREA if s > CROP else cv2.INTER_LINEAR), (x0, y0, s)


def side_for(w, h):
    return max(SCALE * max(w, h), MIN_SIDE)


def read_labels(stem):
    p = f"{D}/labels/{stem}.txt"
    return np.array([list(map(float, l.split())) for l in open(p) if l.strip()]).reshape(-1, 5)


def build_stage2(fold, out_root, reps=4):
    tr = [l.strip() for l in open(f"{D}/splits/fold{fold}_train.txt") if l.strip()]
    va = [l.strip() for l in open(f"{D}/splits/fold{fold}_val.txt") if l.strip()]
    for split, files, rr in (('train', tr, reps), ('val', va, 1)):
        os.makedirs(f"{out_root}/{split}/images", exist_ok=True)
        os.makedirs(f"{out_root}/{split}/labels", exist_ok=True)
        cnt = collections.Counter()
        for p in files:
            stem = os.path.basename(p).rsplit('.', 1)[0]
            img = cv2.imread(p)
            if img is None:
                continue
            H, W = img.shape[:2]
            L = read_labels(stem)
            centres = []   # (cx, cy, w, h) pixel units
            for x in L:
                c = int(x[0])
                if c in LED or c == 9:
                    centres.append((x[1] * W, x[2] * H, x[3] * W, x[4] * H, 'pos'))
                elif c in (0, 1, 2, 3, 4, 8):
                    centres.append((x[1] * W, x[2] * H, x[3] * W, x[4] * H, 'neg'))
            if split == 'train':
                for _ in range(1):
                    centres.append((rng.uniform(0.1, 0.9) * W, rng.uniform(0.2, 0.8) * H, 30, 40, 'neg'))
            for k, (cx, cy, w, h, kind) in enumerate(centres):
                n = rr if kind == 'pos' else (1 if split == 'train' else 0)
                for r in range(n):
                    jit = 0.12 if (split == 'train' and r > 0) else 0.0
                    ccx = cx + rng.uniform(-jit, jit) * max(w, h) * 1.5
                    ccy = cy + rng.uniform(-jit, jit) * max(w, h) * 1.5
                    sc = 1.0 + (rng.uniform(-0.25, 0.25) if (split == 'train' and r > 0) else 0.0)
                    side = side_for(w, h) * sc
                    crop, (x0, y0, s) = crop_square(img, ccx, ccy, side)
                    lab = []
                    for x in L:
                        c = int(x[0])
                        if c not in LED:
                            continue
                        bx, by, bw, bh = x[1] * W, x[2] * H, x[3] * W, x[4] * H
                        if not (x0 <= bx <= x0 + s and y0 <= by <= y0 + s):
                            continue
                        x1, y1, x2, y2 = max(bx - bw / 2, x0), max(by - bh / 2, y0), min(bx + bw / 2, x0 + s), min(by + bh / 2, y0 + s)
                        if x2 - x1 < 2 or y2 - y1 < 2:
                            continue
                        lab.append(f"{LEDMAP[c]} {((x1+x2)/2-x0)/s:.6f} {((y1+y2)/2-y0)/s:.6f} {(x2-x1)/s:.6f} {(y2-y1)/s:.6f}")
                    name = f"{stem}_{k}_{r}"
                    cv2.imwrite(f"{out_root}/{split}/images/{name}.jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    open(f"{out_root}/{split}/labels/{name}.txt", 'w').write("\n".join(lab) + ("\n" if lab else ""))
                    cnt[split] += 1
        print(fold, split, dict(cnt))
    import yaml
    y = {'path': out_root.replace('\\', '/'), 'train': 'train/images', 'val': 'val/images', 'test': 'val/images',
         'nc': 3, 'names': ['red-light', 'green-light', 'yellow-light']}
    yaml.safe_dump(y, open(f"{out_root}/stage2.yaml", 'w'), sort_keys=False)


def nms_class(boxes, scores, thr=0.5):
    from ap_eval import iou_mat
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]; keep.append(i)
        if len(order) == 1:
            break
        ious = iou_mat(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious < thr]
    return keep


def run_cascade(fold, s1_weights, s2_weights, files, beta=0.5, topk=40, s1_conf=0.02, imgsz1=640):
    from ultralytics import YOLO
    from predict_cache import predict_list
    m2 = YOLO(s2_weights)
    # stage 1 uses the validator-equivalent preprocessing (INTER_AREA shrink, as in training) and single-label NMS
    out1 = predict_list(s1_weights, files, imgsz1, conf=s1_conf, iou=0.6, multi_label=False)
    out = {}
    for p in files:
        img = cv2.imread(p); H, W = img.shape[:2]
        pc, pf, pb = out1[p]
        sel = np.where(np.isin(pc, [5, 6, 7, 9]))[0]
        sel = sel[np.argsort(-pf[sel])][:topk]
        crops, meta = [], []
        for k in sel:
            cx, cy, w, h = pb[k][0] * W, pb[k][1] * H, pb[k][2] * W, pb[k][3] * H
            crop, (x0, y0, s) = crop_square(img, cx, cy, side_for(w, h))
            crops.append(crop); meta.append((x0, y0, s, float(pf[k])))
        cls_l, conf_l, box_l = [], [], []
        if crops:
            for (x0, y0, s, c1), r2 in zip(meta, m2.predict(crops, imgsz=CROP, conf=0.01, iou=0.6, verbose=False)):
                b = r2.boxes
                for c, cf, xy in zip(b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy(), b.xywhn.cpu().numpy()):
                    cls_l.append(c + 5); conf_l.append(float(cf) * (c1 ** beta))
                    box_l.append([(x0 + xy[0] * s) / W, (y0 + xy[1] * s) / H, xy[2] * s / W, xy[3] * s / H])
        if cls_l:
            cls_a, conf_a, box_a = np.array(cls_l), np.array(conf_l), np.array(box_l)
            keep = []
            for c in (5, 6, 7):
                idx = np.where(cls_a == c)[0]
                if len(idx):
                    keep += [idx[i] for i in nms_class(box_a[idx], conf_a[idx], 0.5)]
            keep = np.array(keep, int)
            out[p] = (cls_a[keep], conf_a[keep], box_a[keep])
        else:
            out[p] = (np.zeros(0, int), np.zeros(0), np.zeros((0, 4)))
    return out1, out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build'])
    ap.add_argument('--fold', type=int, required=True)
    a = ap.parse_args()
    if a.cmd == 'build':
        build_stage2(a.fold, f"{R}/data/stage2v2_f{a.fold}")
