"""Where does the gain of the second step come from.  BSTLD test video, proposals of the 1280 pixel first step (cached), second step bstld_s2s16.

native      the two step scheme of the paper: crop side max(1.6 h, 64) cut from the native frame, resized to 160 (magnification up to 2.5)
reduced640  the same crops, but cut from the frame after it was reduced to 640 pixels width and enlarged back to 160:
            same network, same proposals, same field of view, half the pixels in each direction
nomag       crop side max(1.6 h, 160) from the native frame: native pixels without enlargement (magnification at most 1)
oracle      crops of side max(1.6 h, 64) around every annotated light (perfect locating, score of stage 1 set to 1): upper bound of reading
Optional second argument S2_RUN evaluates another second step on the 'nomag' crops (for a second step trained without enlargement).
usage: python review_ablation.py [S2_RUN]
"""
import sys, time, json, pickle
import numpy as np
import cv2
from review_common import R, C, test_files, nms_merge, stage2_on_crops, save, read_flags, binned, OUT
from predict_cache import load_gts
from bstld_predict import score

TOPK, T1, BETA = 20, 0.02, 0.5


def crops_for(img, props, mode):
    H, W = img.shape[:2]
    crops, meta = [], []
    if mode == 'reduced640':
        k = 640.0 / W
        small = cv2.resize(img, (640, int(round(H * k))), interpolation=cv2.INTER_AREA)
    for cx, cy, w, h, c1 in props:
        if mode in ('native', 'oracle'):
            crop, (x0, y0, s) = C.crop_square(img, cx, cy, max(1.6 * max(w, h), 64)); kk = 1.0
        elif mode == 'nomag':
            crop, (x0, y0, s) = C.crop_square(img, cx, cy, max(1.6 * max(w, h), 160)); kk = 1.0
        else:
            crop, (x0, y0, s) = C.crop_square(small, cx * k, cy * k, max(1.6 * max(w, h), 64) * k); kk = k
        crops.append(crop); meta.append((x0, y0, s, c1, kk))
    return crops, meta


if __name__ == '__main__':
    from ultralytics import YOLO
    s2run = sys.argv[1] if len(sys.argv) > 1 else 'bstld_s2s16'
    modes = ('native', 'reduced640', 'nomag', 'oracle') if s2run == 'bstld_s2s16' else ('nomag', 'native')
    m2 = YOLO(f"{R}/runs/{s2run}/weights/best.pt")
    files = test_files()
    gts = load_gts(files)
    s1 = pickle.load(open(f"{R}/results/bstld_s1cache_bstld_n1280_test.pkl", 'rb'))
    res = {}
    for mode in modes:
        t0, out = time.time(), {}
        for p in files:
            img = cv2.imread(p); H, W = img.shape[:2]
            if mode == 'oracle':
                g = gts[p]
                props = [(x[1] * W, x[2] * H, x[3] * W, x[4] * H, 1.0) for x in g]
            else:
                pc, pf, pb = s1[p]
                props = [(pb[k][0] * W, pb[k][1] * H, pb[k][2] * W, pb[k][3] * H, float(pf[k])) for k in np.argsort(-pf)[:TOPK] if pf[k] >= T1]
            crops, meta = crops_for(img, props, mode)
            out[p] = nms_merge(*stage2_on_crops(m2, crops, meta, W, H, BETA))
        save(out, f"ablation_{s2run}_{mode}")
        s = score(out, files)
        rows = read_flags(out, gts)
        s['read_by_lamp'] = binned(rows, 0)
        s['read_all'] = float(rows[:, 2].mean())
        res[mode] = s
        print(s2run, mode, 'mAP 3 states %.3f' % s['mAP50_3states'], 'read %.3f' % s['read_all'],
              ' '.join(f"{b['bin']}:{b['read']:.2f}" for b in s['read_by_lamp'] if b['read'] is not None), '%.0fs' % (time.time() - t0), flush=True)
        json.dump(res, open(f"{OUT}/ablation_{s2run}.json", 'w'), indent=1)
