"""Image degradations on the BSTLD test video (every 2nd frame, 4,167 frames): how do the pixel requirements and the gain of the two step
scheme change with blur, noise, exposure and compression.  Inference only, the models are the ones of the paper (trained on clean frames).

Systems per condition: whole frame detector at 1280 pixels (bstld_n1280), and the two step scheme with the same network as first step
(conf 0.02, class agnostic NMS, top 20) and the second step bstld_s2s16 on native crops of the degraded frame.
Reported per condition: mAP over three states, read fraction per lamp diameter bin, located fraction per head length bin at the input.
usage: python review_degrade.py [condition ...]
"""
import sys, time, json
import numpy as np
import cv2
from review_common import R, C, test_files, nms_merge, stage2_on_crops, save, read_flags, binned, OUT
from predict_cache import predict_arrays, load_gts
from bstld_predict import score

CONDS = {
    'clean': None,
    'blur5': ('blur', 5), 'blur9': ('blur', 9),              # horizontal motion blur, kernel length in pixels
    'noise8': ('noise', 8), 'noise16': ('noise', 16),        # additive Gaussian noise, standard deviation in grey values
    'dark05': ('gain', 0.5), 'bright16': ('gain', 1.6),      # exposure gain with clipping at 255
    'jpeg30': ('jpeg', 30), 'jpeg15': ('jpeg', 15),          # JPEG quality
}


def degrade(img, spec, rng):
    if spec is None:
        return img
    kind, v = spec
    if kind == 'blur':
        k = np.zeros((v, v), np.float32); k[v // 2, :] = 1.0 / v
        return cv2.filter2D(img, -1, k)
    if kind == 'noise':
        return np.clip(img.astype(np.float32) + rng.normal(0, v, img.shape), 0, 255).astype(np.uint8)
    if kind == 'gain':
        return np.clip(img.astype(np.float32) * v, 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, v])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def located(s1, gts, topk=20, t1=0.02):
    rows = []
    for p, g in gts.items():
        pc, pf, pb = s1[p]
        sel = [k for k in np.argsort(-pf)[:topk] if pf[k] >= t1]
        for x in g:
            if int(x[0]) == 3:
                continue
            gx0, gy0, gx1, gy1 = (x[1] - x[3] / 2) * 1280, (x[2] - x[4] / 2) * 720, (x[1] + x[3] / 2) * 1280, (x[2] + x[4] / 2) * 720
            ok = False
            for k in sel:
                cx, cy, w, h = pb[k][0] * 1280, pb[k][1] * 720, pb[k][2] * 1280, pb[k][3] * 720
                s = max(1.6 * max(w, h), 64)
                if cx - s / 2 <= gx0 and gx1 <= cx + s / 2 and cy - s / 2 <= gy0 and gy1 <= cy + s / 2:
                    ok = True; break
            rows.append((min(x[3] * 1280, x[4] * 720), max(x[3] * 1280, x[4] * 720), ok))
    return np.array(rows, float)


if __name__ == '__main__':
    from ultralytics import YOLO
    m2 = YOLO(f"{R}/runs/bstld_s2s16/weights/best.pt")
    w1 = f"{R}/runs/bstld_n1280/weights/best.pt"
    files = test_files(step=2)
    gts = load_gts(files)
    conds = sys.argv[1:] or list(CONDS)
    try:
        res = json.load(open(f"{OUT}/degrade.json"))
    except Exception:
        res = {}
    for cond in conds:
        t0 = time.time()
        rng = np.random.default_rng(0)
        plain, s1, two = {}, {}, {}
        for i in range(0, len(files), 64):
            chunk = files[i:i + 64]
            ims = [degrade(cv2.imread(p), CONDS[cond], rng) for p in chunk]
            rp = predict_arrays(w1, ims, 1280, conf=0.001, iou=0.6, batch=8)
            r1 = predict_arrays(w1, ims, 1280, conf=0.02, iou=0.6, multi_label=False, batch=8)
            for p, img, a, b in zip(chunk, ims, rp, r1):
                plain[p] = a; s1[p] = b
                H, W = img.shape[:2]
                pc, pf, pb = b
                crops, meta = [], []
                for k in [k for k in np.argsort(-pf)[:20] if pf[k] >= 0.02]:
                    crop, (x0, y0, s) = C.crop_square(img, pb[k][0] * W, pb[k][1] * H, max(1.6 * max(pb[k][2] * W, pb[k][3] * H), 64))
                    crops.append(crop); meta.append((x0, y0, s, float(pf[k]), 1.0))
                two[p] = nms_merge(*stage2_on_crops(m2, crops, meta, W, H, 0.5))
        save({'plain': plain, 'two': two}, f"degrade_{cond}")
        out = {}
        for name, pr in (('plain1280', plain), ('two1280', two)):
            s = score(pr, files)
            rows = read_flags(pr, gts)
            out[name] = {'mAP50_3states': s['mAP50_3states'], 'AP50': s['AP50'], 'read_all': float(rows[:, 2].mean()), 'read_by_lamp': binned(rows, 0)}
        loc = located(s1, gts)
        out['located_all'] = float(loc[:, 2].mean())
        out['located_by_head'] = binned(loc, 1, [4, 6, 8, 10, 12, 16, 20, 30, 200])
        res[cond] = out
        json.dump(res, open(f"{OUT}/degrade.json", 'w'), indent=1)
        print(cond, 'plain %.3f' % out['plain1280']['mAP50_3states'], 'two step %.3f' % out['two1280']['mAP50_3states'],
              'located %.3f' % out['located_all'], 'read plain %.3f two %.3f' % (out['plain1280']['read_all'], out['two1280']['read_all']),
              '%.0fs' % (time.time() - t0), flush=True)
