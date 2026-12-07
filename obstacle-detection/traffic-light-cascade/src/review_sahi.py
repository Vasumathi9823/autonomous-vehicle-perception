"""Sliced inference (Akyon et al., SAHI) with the whole frame detector of 640 pixels on the BSTLD test video.
Tiles of 640 x 640 native pixels with overlap 0.2 (6 tiles per 1280 x 720 frame) are processed at the 640 pixel input, i.e. at native
resolution, together with the full frame. All detections are merged by class wise NMS. Inference only, no fine tuning on slices.
usage: python review_sahi.py
"""
import time, json
import numpy as np
import cv2
from review_common import R, test_files, nms_merge, save, read_flags, binned, OUT
from predict_cache import predict_arrays, load_gts
from bstld_predict import score


def tiles(H, W, side=640, overlap=0.2):
    step = int(side * (1 - overlap))
    xs = list(range(0, max(W - side, 0) + 1, step)); ys = list(range(0, max(H - side, 0) + 1, step))
    if xs[-1] + side < W: xs.append(W - side)
    if ys[-1] + side < H: ys.append(H - side)
    return [(x, y, min(side, W - x), min(side, H - y)) for y in ys for x in xs]


if __name__ == '__main__':
    w = f"{R}/runs/bstld_n640/weights/best.pt"
    files = test_files()
    gts = load_gts(files)
    out, t0, ntl = {}, time.time(), []
    for p in files:
        img = cv2.imread(p); H, W = img.shape[:2]
        tl = tiles(H, W)
        ntl.append(len(tl))
        full = predict_arrays(w, [img], 640, conf=0.001, iou=0.6)[0]
        res = predict_arrays(w, [img[y:y + h, x:x + ww] for (x, y, ww, h) in tl], 640, conf=0.001, iou=0.6)
        cl, cf, bx = [full[0]], [full[1]], [full[2]]
        for (x, y, ww, h), (c, f, b) in zip(tl, res):
            if len(c):
                cl.append(c); cf.append(f)
                bx.append(np.stack([(x + b[:, 0] * ww) / W, (y + b[:, 1] * h) / H, b[:, 2] * ww / W, b[:, 3] * h / H], 1))
        out[p] = nms_merge(cl, cf, bx)
    save(out, "sahi_n640")
    s = score(out, files)
    rows = read_flags(out, gts)
    s['read_by_lamp'] = binned(rows, 0); s['read_all'] = float(rows[:, 2].mean()); s['tiles_per_frame'] = float(np.mean(ntl))
    json.dump(s, open(f"{OUT}/sahi_n640.json", 'w'), indent=1)
    print('SAHI 640 tiles %.1f' % np.mean(ntl), 'mAP 3 states %.3f' % s['mAP50_3states'], 'read %.3f' % s['read_all'],
          ' '.join(f"{b['bin']}:{b['read']:.2f}" for b in s['read_by_lamp'] if b['read'] is not None), '%.0fs' % (time.time() - t0), flush=True)
