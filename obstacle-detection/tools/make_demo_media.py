"""Make the animated demos for the repository (GIF).
  1. cascade_bstld.gif   two stage cascade on 120 consecutive frames of the BSTLD test video (stage 1 proposals, stage 2 crops, fused states)
  2. cascade_testbed.gif the testbed detector (all object classes) on frames of the 1/10 scale track
Uses the weights shipped in Jetson_kit/models. Illustration only, not a benchmark: display threshold 0.30 on the fused score.
usage: python make_demo_media.py OUTDIR
"""
import os, sys, glob, math
import numpy as np, cv2, torch, torchvision
from PIL import Image
from ultralytics import YOLO

R = r"<PROJECT_ROOT>\Revision_2026"
K = R + r"\Jetson_kit"
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
STATE_COL = {'red': (60, 60, 235), 'green': (80, 200, 60), 'yellow': (30, 210, 250), 'off': (170, 170, 170),
             'red-light': (60, 60, 235), 'green-light': (80, 200, 60), 'yellow-light': (30, 210, 250)}
OTHER_COL = {'stop': (40, 40, 200), 'pedestrian-crossing': (200, 120, 30), 'car': (200, 60, 160), '3-way-intersection': (160, 120, 40),
             '4-way-intersection': (160, 120, 40), 'slow': (0, 140, 255)}


def rect(H, W, s):
    return [int(np.ceil(H * s / max(H, W) / 32) * 32), int(np.ceil(W * s / max(H, W) / 32) * 32)]


def crop_square(img, cx, cy, side, out=160):
    H, W = img.shape[:2]
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = max(int(round(side)), 4)
    patch = np.full((s, s, 3), 114, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return cv2.resize(patch, (out, out), interpolation=cv2.INTER_AREA if s > out else cv2.INTER_LINEAR), (x0, y0, s)


class Cascade:
    def __init__(self, w1, w2, s1, prop_cls=None, topk=20, t1=0.02, beta=0.5):
        self.m1, self.m2 = YOLO(w1), YOLO(w2)
        self.s1, self.prop_cls, self.topk, self.t1, self.beta = s1, prop_cls, topk, t1, beta
        self.n1, self.n2 = self.m1.names, self.m2.names

    def __call__(self, im):
        H, W = im.shape[:2]
        hw = rect(H, W, self.s1)
        r = self.m1.predict(im, imgsz=hw, conf=self.t1, iou=0.6, agnostic_nms=True, half=True, device=0, verbose=False)[0].boxes
        xywh, cf, cl1 = r.xywh.cpu().numpy(), r.conf.cpu().numpy(), r.cls.cpu().numpy().astype(int)
        order = [k for k in np.argsort(-cf) if (self.prop_cls is None or cl1[k] in self.prop_cls)][:self.topk]
        props = [(xywh[k], cf[k]) for k in order]
        crops, meta = [], []
        for (cx, cy, w, h), s1 in props:
            c, (x0, y0, s) = crop_square(im, cx, cy, max(1.6 * max(w, h), 64), 160)
            crops.append(c); meta.append((x0, y0, s, s1))
        bx, cl, sc, ci = [], [], [], []
        for s0 in range(0, len(crops), 8):
            for j, ((x0, y0, s, s1), rr) in enumerate(zip(meta[s0:s0 + 8], self.m2.predict(crops[s0:s0 + 8], imgsz=160, conf=0.01, iou=0.6, half=True, device=0, verbose=False))):
                b = rr.boxes
                if len(b):
                    xy = b.xyxy.cpu().numpy() * (s / 160.0)
                    xy[:, [0, 2]] += x0; xy[:, [1, 3]] += y0
                    bx.append(xy); cl.append(b.cls.cpu().numpy().astype(int)); sc.append(b.conf.cpu().numpy() * s1 ** self.beta); ci.append(np.full(len(b), s0 + j))
        if bx:
            bx, cl, sc, ci = np.concatenate(bx), np.concatenate(cl), np.concatenate(sc), np.concatenate(ci)
            k = torchvision.ops.batched_nms(torch.from_numpy(bx).float(), torch.from_numpy(sc).float(), torch.from_numpy(cl).long(), 0.5).numpy()
            bx, cl, sc, ci = bx[k], cl[k], sc[k], ci[k]
        else:
            bx, cl, sc, ci = np.zeros((0, 4)), np.zeros(0, int), np.zeros(0), np.zeros(0, int)
        return props, crops, (bx, cl, sc, ci), r


def label(img, text, org, col, scale=0.5, th=1):
    (w, h), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
    x, y = org
    cv2.rectangle(img, (x, y - h - 4), (x + w + 4, y + b - 2), col, -1)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255) if col != STATE_COL['yellow'] else (0, 0, 0), th, cv2.LINE_AA)


def save_gif(frames_bgr, path, fps, colors=64, width=None):
    if width:
        frames_bgr = [cv2.resize(f, (width, int(f.shape[0] * width / f.shape[1])), interpolation=cv2.INTER_AREA) for f in frames_bgr]
    ims = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).convert('P', palette=Image.ADAPTIVE, colors=colors) for f in frames_bgr]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0, optimize=True, disposal=2)
    print(path, round(os.path.getsize(path) / 1e6, 2), 'MB', len(ims), 'frames')


def panel_bstld(im, res, names2, thr=0.30, W=800):
    props, crops, (bx, cl, sc, ci), _ = res
    H0, W0 = im.shape[:2]
    f = W / W0
    left = cv2.resize(im, (W, int(H0 * f)), interpolation=cv2.INTER_AREA)
    for (cx, cy, w, h), s1 in props:                                  # stage 1 proposals, thin gray
        x0, y0, x1, y1 = [int(v * f) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)]
        cv2.rectangle(left, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), (200, 200, 200), 1, cv2.LINE_AA)
    shown = [k for k in np.argsort(-sc) if sc[k] >= thr][:6]
    for k in shown:                                                   # stage 2 states, coloured
        x0, y0, x1, y1 = [v * f for v in bx[k]]
        n = names2[cl[k]]
        col = STATE_COL.get(n, (200, 200, 200))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hw_ = max((x1 - x0) / 2, 5) + 4; hh_ = max((y1 - y0) / 2, 5) + 4
        cv2.rectangle(left, (int(cx - hw_), int(cy - hh_)), (int(cx + hw_), int(cy + hh_)), col, 2, cv2.LINE_AA)
        label(left, f"{n} {sc[k]:.2f}", (int(cx - hw_), int(cy - hh_) - 2), col, 0.45)
    right = np.full((left.shape[0], 170, 3), 30, np.uint8)
    cv2.putText(right, 'Stage 2 input', (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(right, '160 x 160 crops', (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 170, 170), 1, cv2.LINE_AA)
    used = []
    for k in shown:
        if ci[k] not in used:
            used.append(ci[k])
    for slot, j in enumerate(used[:3]):
        y = 48 + slot * 130
        c = cv2.resize(crops[j], (120, 120), interpolation=cv2.INTER_CUBIC)
        right[y:y + 120, 25:145] = c
        cv2.rectangle(right, (25, y), (145, y + 120), (200, 200, 200), 1)
    top = np.full((30, left.shape[1] + 170, 3), 30, np.uint8)
    cv2.putText(top, 'Stage 1: YOLO11n at 640 px, top 20 proposals (gray)  ->  Stage 2: YOLO11n on full resolution crops (colored)', (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([top, np.hstack([left, right])]), len(shown)


def cascade_bstld():
    casc = Cascade(K + r"\models\bstld_n640.pt", K + r"\models\bstld_s2s16.pt", 640)
    fs = sorted(glob.glob(K + r"\frames_bstld\*.jpg"))
    ims = [cv2.imread(f) for f in fs]
    counts = []
    for im in ims:
        props, crops, (bx, cl, sc, ci), _ = casc(im)
        counts.append(int((sc >= 0.30).sum()))
    counts = np.array(counts)
    win = 120
    best = max(range(0, len(ims) - win), key=lambda s: counts[s:s + win].sum())
    sel = list(range(best, best + win, 3))
    print('bstld window', best, best + win, 'detections', counts[best:best + win].sum())
    frames = []
    for i in sel:
        out, _ = panel_bstld(ims[i], casc(ims[i]), casc.n2)
        frames.append(out)
    save_gif(frames, os.path.join(OUT, 'cascade_bstld.gif'), 8, 64, 820)
    cv2.imwrite(os.path.join(OUT, 'cascade_bstld_still.jpg'), frames[len(frames) // 2], [cv2.IMWRITE_JPEG_QUALITY, 90])


def cascade_testbed():
    casc = Cascade(K + r"\models\v3_n320.pt", K + r"\models\v3s2s16.pt", 320, prop_cls={5, 6, 7, 9})
    fs = sorted(glob.glob(K + r"\frames_testbed\*.jpg"))
    keep = []
    for fp in fs:
        _, _, (bx_, cl_, sc_, ci_), _ = casc(cv2.imread(fp))
        keep.append((int((sc_ >= 0.30).sum()), fp))
    with_state = [fp for n, fp in keep if n > 0]
    fs = sorted(with_state)[:30] if len(with_state) >= 12 else sorted(fp for _, fp in keep)[:30]
    print('testbed frames with a light state:', len(with_state))
    frames = []
    W = 800
    for fpath in fs:
        im = cv2.imread(fpath)
        props, crops, (bx, cl, sc, ci), r1 = casc(im)
        f = W / im.shape[1]
        left = cv2.resize(im, (W, int(im.shape[0] * f)), interpolation=cv2.INTER_AREA)
        b1 = casc.m1.predict(im, imgsz=rect(im.shape[0], im.shape[1], 320), conf=0.35, iou=0.6, half=True, device=0, verbose=False)[0].boxes
        for xy, c, p in zip(b1.xyxy.cpu().numpy(), b1.cls.cpu().numpy().astype(int), b1.conf.cpu().numpy()):
            n = casc.n1[c]
            if n in ('red-light', 'green-light', 'yellow-light', 'traffic-light'):
                continue
            col = OTHER_COL.get(n, (200, 200, 200))
            x0, y0, x1, y1 = [int(v * f) for v in xy]
            cv2.rectangle(left, (x0, y0), (x1, y1), col, 2, cv2.LINE_AA)
            label(left, f"{n} {p:.2f}", (x0, max(y0, 14)), col, 0.5)
        for k in [k for k in np.argsort(-sc) if sc[k] >= 0.30][:4]:
            x0, y0, x1, y1 = [v * f for v in bx[k]]
            n = casc.n2[cl[k]]; col = STATE_COL[n]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            hw_ = max((x1 - x0) / 2, 8) + 5; hh_ = max((y1 - y0) / 2, 8) + 5
            cv2.rectangle(left, (int(cx - hw_), int(cy - hh_)), (int(cx + hw_), int(cy + hh_)), col, 2, cv2.LINE_AA)
            label(left, f"{n} {sc[k]:.2f}", (int(cx - hw_), int(cy - hh_) - 2), col, 0.5)
        top = np.full((30, left.shape[1], 3), 30, np.uint8)
        cv2.putText(top, 'Scaled testbed: stage 1 detects all classes at 320 px, stage 2 reads the light state', (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        frames.append(np.vstack([top, left]))
    save_gif(frames, os.path.join(OUT, 'cascade_testbed.gif'), 3, 64, 680)
    cv2.imwrite(os.path.join(OUT, 'cascade_testbed_still.jpg'), frames[len(frames) // 3], [cv2.IMWRITE_JPEG_QUALITY, 90])


if __name__ == '__main__':
    cascade_bstld()
    cascade_testbed()
