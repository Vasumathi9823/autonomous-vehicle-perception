"""Following lights across frames on the BSTLD test video: fixed key frame interval N and an adaptive interval.

fixed N      the search of the whole frame (stage 1, cached) runs every N th frame, the crops of other frames are centred on the boxes of the previous frame
adaptive     as fixed N = NMAX, and in addition a search runs when a light was lost: the number of output boxes with score >= 0.25 in the previous
             frame is smaller than in the frame before it.  The rule is fixed in advance and not tuned on the test video.
Saves the predictions and the key frame flags of every mode, for the delay analysis and the bootstrap in review_stats.py.
usage: python review_temporal.py S1_RUN [S1_RUN ...]      e.g. bstld_n960 bstld_n1280
"""
import sys, time, pickle
import numpy as np
import cv2
from review_common import R, C, test_files, side_for, nms_merge, stage2_on_crops, save, OUT
from bstld_predict import score

TOPK, T1, BETA = 20, 0.02, 0.5


def run(files, s1, m2, N, adaptive=False):
    out, prev, prev2n, keys, ncr, last_key = {}, None, None, [], [], -10 ** 9
    for i, p in enumerate(files):
        img = cv2.imread(p); H, W = img.shape[:2]
        n_prev = int((prev[1] >= 0.25).sum()) if prev is not None else 0
        lost = adaptive and prev2n is not None and n_prev < prev2n
        key = prev is None or (i - last_key) >= N or lost
        if key:
            last_key = i
            pc, pf, pb = s1[p]
        else:
            pc, pf, pb = prev
        sel = [k for k in np.argsort(-pf)[:TOPK] if pf[k] >= T1]
        crops, meta = [], []
        for k in sel:
            cx, cy, w, h = pb[k][0] * W, pb[k][1] * H, pb[k][2] * W, pb[k][3] * H
            crop, (x0, y0, s) = C.crop_square(img, cx, cy, side_for(w, h))
            crops.append(crop); meta.append((x0, y0, s, float(pf[k]), 1.0))
        out[p] = nms_merge(*stage2_on_crops(m2, crops, meta, W, H, BETA))
        keys.append(key); ncr.append(len(crops))
        prev2n = n_prev
        prev = out[p]
    return out, np.array(keys), np.array(ncr)


if __name__ == '__main__':
    from ultralytics import YOLO
    m2 = YOLO(f"{R}/runs/bstld_s2s16/weights/best.pt")
    files = test_files()
    import os, json
    modes = os.environ.get('MODES', 'N1,N5,N10,A10,A30').split(',')
    sf = f"{OUT}/temporal_summary.json"
    summary = json.load(open(sf)) if os.path.exists(sf) else {}
    for run_name in sys.argv[1:]:
        s1 = pickle.load(open(f"{R}/results/bstld_s1cache_{run_name}_test.pkl", 'rb'))
        for mode in modes:
            t0 = time.time()
            N = int(mode[1:])
            pr, keys, ncr = run(files, s1, m2, N, adaptive=mode[0] == 'A')
            save({'preds': pr, 'keys': keys, 'ncrops': ncr}, f"temporal_{run_name}_{mode}")
            s = score(pr, files)
            s.update({'key_fraction': float(keys.mean()), 'mean_crops': float(ncr.mean())})
            summary[f"{run_name}_{mode}"] = s
            print(run_name, mode, 'mAP 3 states %.3f' % s['mAP50_3states'], 'key fraction %.3f' % keys.mean(), 'crops %.2f' % ncr.mean(), '%.0fs' % (time.time() - t0), flush=True)
            json.dump(summary, open(f"{OUT}/temporal_summary.json", 'w'), indent=1)
