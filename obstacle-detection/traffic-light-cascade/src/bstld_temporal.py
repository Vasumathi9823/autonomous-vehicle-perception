"""Carry boxes between frames: stage 1 only on every N th frame of a video, stage 2 on every frame.

BSTLD test = one continuous recording (8334 frames, id step 2, about 15 Hz).  On a key frame the proposals come from stage 1 (cached, so it is not rerun here;
its cost is added analytically).  On the other frames the proposals are the detections of the previous frame (boxes of the previous frame are used as crop centres),
so only the small stage 2 network runs.  No setting is tuned on the test video: the proposal budget top K and score floor t are the same as on key frames.
usage: python bstld_temporal.py S1_RUN S2_RUN SCALE MIN_SIDE TAG BETA TOPK T1 N [N ...]      -> EffDet/results/bstld_temporal_<TAG>.json
"""
import os, sys, json, glob, pickle, time
import numpy as np
import cv2
R = "<PROJECT_ROOT>/Revision_2026"
sys.path.insert(0, R + "/code")
sys.path.insert(0, R + "/EffDet/code")
os.environ.setdefault("WANDB_DISABLED", "true")
import cascade as C
from bstld_predict import score
C.CROP = 160


def run_video(files, s1, m2, scale, min_side, beta, topk, t1, N):
    side_for = lambda w, h: max(scale * max(w, h), min_side)
    out, prev, ncrops, key_frames = {}, None, [], 0
    for i, p in enumerate(files):
        img = cv2.imread(p)
        H, W = img.shape[:2]
        if i % N == 0 or prev is None:
            key_frames += 1
            pc, pf, pb = s1[p]
            sel = np.argsort(-pf)[:topk]
            props = [(pb[k][0] * W, pb[k][1] * H, pb[k][2] * W, pb[k][3] * H, float(pf[k])) for k in sel if pf[k] >= t1]
        else:
            pc, pf, pb = prev
            sel = np.argsort(-pf)[:topk]
            props = [(pb[k][0] * W, pb[k][1] * H, pb[k][2] * W, pb[k][3] * H, float(pf[k])) for k in sel if pf[k] >= t1]
        crops, meta = [], []
        for cx, cy, w, h, sc in props:
            crop, (x0, y0, s) = C.crop_square(img, cx, cy, side_for(w, h))
            crops.append(crop)
            meta.append((x0, y0, s, sc))
        cl, cf, bx = [], [], []
        if crops:
            for (x0, y0, s, c1), r in zip(meta, m2.predict(crops, imgsz=160, conf=0.01, iou=0.6, verbose=False)):
                b = r.boxes
                xy = b.xywhn.cpu().numpy()
                if len(xy):
                    cl.append(b.cls.cpu().numpy().astype(int))
                    cf.append(b.conf.cpu().numpy() * c1 ** beta)
                    bx.append(np.stack([(x0 + xy[:, 0] * s) / W, (y0 + xy[:, 1] * s) / H, xy[:, 2] * s / W, xy[:, 3] * s / H], 1))
        ncrops.append(len(crops))
        if cl:
            ca, fa, ba = np.concatenate(cl), np.concatenate(cf), np.concatenate(bx)
            keep = []
            for c in range(4):
                idx = np.where(ca == c)[0]
                if len(idx):
                    keep += [idx[j] for j in C.nms_class(ba[idx], fa[idx], 0.5)]
            keep = np.array(keep, int)
            out[p] = (ca[keep], fa[keep], ba[keep])
        else:
            out[p] = (np.zeros(0, int), np.zeros(0), np.zeros((0, 4)))
        prev = out[p]
    return out, float(np.mean(ncrops)), key_frames / len(files)


if __name__ == '__main__':
    s1run, s2run, scale, min_side, tag, beta, topk, t1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5], float(sys.argv[6]), int(sys.argv[7]), float(sys.argv[8])
    Ns = [int(x) for x in sys.argv[9:]]
    from ultralytics import YOLO
    m2 = YOLO(f"{R}/runs/{s2run}/weights/best.pt")
    files = sorted((q.replace(chr(92), "/") for q in glob.glob(f"{R}/data/bstld/test/images/*.png")), key=lambda f: int(os.path.basename(f)[:-4]))
    s1 = pickle.load(open(f"{R}/results/bstld_s1cache_{s1run}_test.pkl", 'rb'))
    res = {}
    for N in Ns:
        t0 = time.time()
        pr, mc, kf = run_video(files, s1, m2, scale, min_side, beta, topk, t1, N)
        s = score(pr, files)
        s['mean_crops'] = mc
        s['key_frame_fraction'] = kf
        res[f"N{N}"] = s
        print('N', N, 'mAP50 3 states %.3f 4cls %.3f' % (s['mAP50_3states'], s['mAP50_4cls']), 'mean crops %.2f' % mc, 'key frame fraction %.2f' % kf, '%.0fs' % (time.time() - t0), flush=True)
        json.dump(res, open(f"{R}/EffDet/results/bstld_temporal_{tag}.json", 'w'), indent=1)
