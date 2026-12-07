"""Two step scheme on top of a larger first step network: YOLO11s at 960 pixels (runs/bstld_s960) as the first step, with the second step
of the paper (bstld_s2s16, YOLO11n on 160 pixel native crops). Same settings as the paper: score floor 0.02, class agnostic NMS, top 20,
crop side max(1.6 h, 64), fusion s2 * s1**0.5, class wise NMS.  Compared with YOLO11s applied to the whole frame (bstld_s960_test.pkl).
BSTLD test video. Saves review/cascade_s960.pkl and prints mAP and read fractions at precision 0.9.
usage: python review_s960_cascade.py
"""
import time, json, pickle
import numpy as np
import cv2
from review_common import R, C, test_files, nms_merge, stage2_on_crops, save, read_flags, binned, frame_records, OUT
from predict_cache import predict_arrays, load_gts
from bstld_predict import score
from review_matched import thr_at_precision

if __name__ == '__main__':
    from ultralytics import YOLO
    m2 = YOLO(f"{R}/runs/bstld_s2s16/weights/best.pt")
    w1 = f"{R}/runs/bstld_s960/weights/best.pt"
    files = test_files()
    gts = load_gts(files)
    t0, out, ncr = time.time(), {}, []
    for i in range(0, len(files), 64):
        chunk = files[i:i + 64]
        ims = [cv2.imread(p) for p in chunk]
        r1 = predict_arrays(w1, ims, 960, conf=0.02, iou=0.6, multi_label=False, batch=8)
        for p, img, (pc, pf, pb) in zip(chunk, ims, r1):
            H, W = img.shape[:2]
            crops, meta = [], []
            for k in [k for k in np.argsort(-pf)[:20] if pf[k] >= 0.02]:
                crop, (x0, y0, s) = C.crop_square(img, pb[k][0] * W, pb[k][1] * H, max(1.6 * max(pb[k][2] * W, pb[k][3] * H), 64))
                crops.append(crop); meta.append((x0, y0, s, float(pf[k]), 1.0))
            ncr.append(len(crops))
            out[p] = nms_merge(*stage2_on_crops(m2, crops, meta, W, H, 0.5))
    save(out, "cascade_s960")
    res = {'mean_crops': float(np.mean(ncr))}
    for name, pr in (('two_s960', out), ('plain_s960', pickle.load(open(f"{R}/results/bstld_s960_test.pkl", 'rb')))):
        s = score(pr, files)
        t = thr_at_precision(frame_records(pr, gts), 0.9)
        rows = read_flags(pr, gts, conf=t)
        res[name] = {'mAP50_3states': s['mAP50_3states'], 'AP50': s['AP50'], 'mAP50_4cls': s['mAP50_4cls'], 'mAP50_weighted': s['mAP50_weighted'],
                     'mAP50_95_4cls': s['mAP50_95_4cls'], 'threshold': t, 'read_all': float(rows[:, 2].mean()), 'by_lamp': binned(rows, 0)}
        print(name, 'mAP3 %.3f' % s['mAP50_3states'], {k: round(v, 3) for k, v in s['AP50'].items()}, '4cls %.3f w %.3f ap95 %.3f' %
              (s['mAP50_4cls'], s['mAP50_weighted'], s['mAP50_95_4cls']), '| P0.9 thr %.3f read %.3f |' % (t, rows[:, 2].mean()),
              ' '.join(f"{b['bin']}:{b['read']:.2f}" for b in res[name]['by_lamp'] if b['read'] is not None), flush=True)
    print('mean crops %.2f' % res['mean_crops'], '%.0fs' % (time.time() - t0))
    json.dump(res, open(f"{OUT}/cascade_s960.json", 'w'), indent=1)
