"""Onboard latency of the paper's configurations on the Jetson Orin Nano (any CUDA machine works).

Times end to end per frame, image already in memory (camera and disk excluded), with TensorRT FP16 engines built on this device.
Modes
  plain   one detector on the whole frame at --imgsz (the usual practice)
  two     the two step scheme of the paper: first step on the frame resized to --s1-imgsz, top --topk proposals with score >= --t1,
          native square crops of side max(--scale * h, --min-side) resized to --crop, second step on all crops as one batch,
          map back, fused score s2 * s1**beta, class wise NMS. With --N > 1 the first step runs only on key frames (every N-th frame)
          and the boxes of frame t are the proposals of frame t+1 (Section IV of the paper).
Reported (JSON and screen): mean, median, 95th and 99th percentile per frame, separately for key frames and other frames, mean time of
each stage (first step, crops, second step, merge), crops per frame.
Defaults are the paper settings: topk 20, t1 0.02, beta 0.5, scale 1.6, min side 64, crop 160.

examples
  python3 bench.py plain --weights models/bstld_n1280.pt --imgsz 1280 --frames frames_bstld --out results/plain_1280.json
  python3 bench.py two --s1 models/v3_n320.pt --s1-imgsz 320 --s2 models/v3s2s16.pt --frames frames_testbed --N 5 --out results/two_320_N5.json
  add --no-trt to time the PyTorch FP16 model instead (for comparison only)
  add --loops 10 to repeat the frame list (sustained run, thermal check)
"""
import argparse, glob, os, time, json
import numpy as np
import cv2


def rect(H, W, s):
    """letterbox shape used by Ultralytics for a long side of s (multiples of 32)."""
    return [int(np.ceil(H * s / max(H, W) / 32) * 32), int(np.ceil(W * s / max(H, W) / 32) * 32)]


def load(weights, hw, batch, trt, dynamic=False):
    from ultralytics import YOLO
    if not trt:
        return YOLO(weights)
    tag = f"_{hw[0]}x{hw[1]}_b{batch}{'d' if dynamic else ''}.engine"
    eng = weights[:-3] + tag
    if not os.path.exists(eng):
        print('building TensorRT FP16 engine', eng, '(several minutes on the first run)', flush=True)
        out = YOLO(weights).export(format='engine', half=True, imgsz=list(hw), batch=batch, dynamic=dynamic, simplify=True, device=0)
        os.replace(out, eng)
    return YOLO(eng, task='detect')


def frames_list(folder, n):
    fs = sorted(glob.glob(os.path.join(folder, '*.png')) + glob.glob(os.path.join(folder, '*.jpg')))
    if not fs:
        raise SystemExit(f'no .png or .jpg frames in {folder}')
    return [cv2.imread(f) for f in fs[:n]]


def crop_square(img, cx, cy, side, out=160):
    H, W = img.shape[:2]
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = max(int(round(side)), 4)
    patch = np.full((s, s, 3), 114, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return cv2.resize(patch, (out, out), interpolation=cv2.INTER_AREA if s > out else cv2.INTER_LINEAR), (x0, y0, s)


def nms_classwise(cls, conf, xyxy, iou=0.5):
    import torch, torchvision
    if len(cls) == 0:
        return np.zeros(0, int)
    keep = torchvision.ops.batched_nms(torch.from_numpy(xyxy).float(), torch.from_numpy(conf).float(), torch.from_numpy(cls).long(), iou)
    return keep.numpy()


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else None


def summary(total, key, parts, ncr):
    total, key = np.array(total), np.array(key, bool)
    out = {'frames': int(len(total)), 'mean_ms': float(total.mean()), 'median_ms': float(np.median(total)), 'p95_ms': pct(total, 95),
           'p99_ms': pct(total, 99), 'max_ms': float(total.max()), 'fps_mean': float(1000.0 / total.mean()),
           'key_frames': int(key.sum()), 'key_mean_ms': float(total[key].mean()) if key.any() else None,
           'nonkey_mean_ms': float(total[~key].mean()) if (~key).any() else None}
    for k, v in parts.items():
        out[f'stage_{k}_mean_ms'] = float(np.mean(v)) if len(v) else None
    if ncr:
        out.update({'mean_crops': float(np.mean(ncr)), 'p99_crops': pct(ncr, 99), 'max_crops': int(np.max(ncr))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['plain', 'two'])
    ap.add_argument('--weights'); ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--s1'); ap.add_argument('--s1-imgsz', type=int, default=320)
    ap.add_argument('--s2'); ap.add_argument('--crop', type=int, default=160)
    ap.add_argument('--frames', required=True); ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--warmup', type=int, default=20); ap.add_argument('--loops', type=int, default=1)
    ap.add_argument('--N', type=int, default=1, help='key frame interval of the first step')
    ap.add_argument('--topk', type=int, default=20); ap.add_argument('--t1', type=float, default=0.02)
    ap.add_argument('--beta', type=float, default=0.5); ap.add_argument('--scale', type=float, default=1.6)
    ap.add_argument('--min-side', type=int, default=64); ap.add_argument('--max-batch', type=int, default=8)
    ap.add_argument('--no-trt', action='store_true'); ap.add_argument('--out', default='results/bench.json')
    a = ap.parse_args()
    trt = not a.no_trt
    frames = frames_list(a.frames, a.n)
    H, W = frames[0].shape[:2]
    seq = frames[:a.warmup] + frames * a.loops
    total, key, ncr = [], [], []
    parts = {'first': [], 'crops': [], 'second': [], 'merge': []}
    if a.mode == 'plain':
        hw = rect(H, W, a.imgsz)
        m = load(a.weights, hw, 1, trt)
        for i, im in enumerate(seq):
            t0 = time.perf_counter()
            r = m.predict(im, imgsz=hw, conf=0.001, iou=0.6, half=True, verbose=False)[0]
            _ = r.boxes.xyxy.cpu().numpy()
            if i >= a.warmup:
                total.append((time.perf_counter() - t0) * 1000); key.append(True)
        res = summary(total, key, {}, None)
    else:
        hw1 = rect(H, W, a.s1_imgsz)
        m1 = load(a.s1, hw1, 1, trt)
        m2 = load(a.s2, [a.crop, a.crop], a.max_batch, trt, dynamic=True)
        props = None                                   # list of (cx, cy, w, h, score) in frame pixels
        for i, im in enumerate(seq):
            is_key = (i - a.warmup) % a.N == 0 if i >= a.warmup else (i % a.N == 0)
            t0 = time.perf_counter()
            if is_key or props is None:
                b = m1.predict(im, imgsz=hw1, conf=a.t1, iou=0.6, agnostic_nms=True, half=True, verbose=False)[0].boxes
                xywh, cf = b.xywh.cpu().numpy(), b.conf.cpu().numpy()
                props = [(*xywh[k], cf[k]) for k in np.argsort(-cf)[:a.topk] if cf[k] >= a.t1]
            t1 = time.perf_counter()
            crops, meta = [], []
            for cx, cy, w, h, s1 in props:
                c, (x0, y0, s) = crop_square(im, cx, cy, max(a.scale * max(w, h), a.min_side), a.crop)
                crops.append(c); meta.append((x0, y0, s, s1))
            t2 = time.perf_counter()
            cl, cf2, bx = [], [], []
            for s0 in range(0, len(crops), a.max_batch):
                for (x0, y0, s, s1), r in zip(meta[s0:s0 + a.max_batch],
                                              m2.predict(crops[s0:s0 + a.max_batch], imgsz=a.crop, conf=0.01, iou=0.6, half=True, verbose=False)):
                    bb = r.boxes
                    if len(bb):
                        xyxy = bb.xyxy.cpu().numpy() * (s / a.crop)
                        xyxy[:, [0, 2]] += x0; xyxy[:, [1, 3]] += y0
                        bx.append(xyxy); cl.append(bb.cls.cpu().numpy().astype(int)); cf2.append(bb.conf.cpu().numpy() * s1 ** a.beta)
            t3 = time.perf_counter()
            if bx:
                bx, cl, cf2 = np.concatenate(bx), np.concatenate(cl), np.concatenate(cf2)
                k = nms_classwise(cl, cf2, bx)
                bx, cl, cf2 = bx[k], cl[k], cf2[k]
                o = [j for j in np.argsort(-cf2)[:a.topk] if cf2[j] >= a.t1]
                props = [((bx[j, 0] + bx[j, 2]) / 2, (bx[j, 1] + bx[j, 3]) / 2, bx[j, 2] - bx[j, 0], bx[j, 3] - bx[j, 1], cf2[j]) for j in o]
            else:
                props = []
            t4 = time.perf_counter()
            if i >= a.warmup:
                total.append((t4 - t0) * 1000); key.append(is_key); ncr.append(len(crops))
                for name, d in zip(('first', 'crops', 'second', 'merge'), (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
                    if name != 'first' or is_key:
                        parts[name].append(d * 1000)
        res = summary(total, key, parts, ncr)
    res.update({'mode': a.mode, 'tensorrt_fp16': trt, 'frame_hw': [H, W], 'args': vars(a)})
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items() if k != 'args'}, indent=1))


if __name__ == '__main__':
    main()
