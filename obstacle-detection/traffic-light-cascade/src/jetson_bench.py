"""Latency benchmark for traffic light detectors on an embedded GPU (written for the Jetson Orin Nano, runs on any CUDA machine).

It times three things on the SAME frames, end to end per frame (image already in memory, so camera and disk are excluded):
  plain      one YOLO model on the whole frame at the given input size (the usual practice)
  cascade    stage 1 on the downscaled frame, then stage 2 on native resolution crops around the proposals
Reported: mean, median, 95th and 99th percentile latency in milliseconds, frames per second, mean number of stage 2 crops.
Use TensorRT FP16 (default) for a realistic embedded figure.  Set the power mode first, e.g.  sudo nvpmodel -m 0 && sudo jetson_clocks

usage examples (run on the Jetson, from a folder that contains the .pt files and a few hundred test frames):
  python jetson_bench.py plain   --weights bstld_n1280.pt --imgsz 1280 --frames frames/ --n 300
  python jetson_bench.py cascade --s1 bstld_n960.pt --s1-imgsz 960 --s2 bstld_s2.pt --frames frames/ --n 300 --topk 8 --t1 0.05 --scale 1.6 --min-side 64
Add  --no-trt  to time the PyTorch FP16 model instead of a TensorRT engine.
"""
import argparse, glob, os, time, json
import numpy as np
import cv2


def load(weights, imgsz_hw, batch, trt):
    from ultralytics import YOLO
    if not trt:
        return YOLO(weights)
    eng = weights.replace('.pt', f'_{imgsz_hw[0]}x{imgsz_hw[1]}_b{batch}.engine')
    if not os.path.exists(eng):
        m = YOLO(weights)
        m.export(format='engine', half=True, imgsz=list(imgsz_hw), batch=batch, dynamic=batch > 1, simplify=True, device=0)
        os.replace(weights.replace('.pt', '.engine'), eng)
    return YOLO(eng, task='detect')


def frames_list(folder, n):
    fs = sorted(glob.glob(os.path.join(folder, '*.png')) + glob.glob(os.path.join(folder, '*.jpg')))
    return [cv2.imread(f) for f in fs[:n]]


def stats(ms, extra=None):
    a = np.array(ms)
    out = {'frames': len(a), 'mean_ms': float(a.mean()), 'median_ms': float(np.median(a)), 'p95_ms': float(np.percentile(a, 95)),
           'p99_ms': float(np.percentile(a, 99)), 'fps_mean': float(1000.0 / a.mean())}
    if extra:
        out.update(extra)
    return out


def crop_square(img, cx, cy, side, out=160):
    H, W = img.shape[:2]
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = max(int(round(side)), 4)
    patch = np.full((s, s, 3), 114, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return cv2.resize(patch, (out, out), interpolation=cv2.INTER_AREA if s > out else cv2.INTER_LINEAR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['plain', 'cascade'])
    ap.add_argument('--weights'); ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--s1'); ap.add_argument('--s1-imgsz', type=int, default=960)
    ap.add_argument('--s2'); ap.add_argument('--crop', type=int, default=160)
    ap.add_argument('--frames', required=True); ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--topk', type=int, default=8); ap.add_argument('--t1', type=float, default=0.05)
    ap.add_argument('--scale', type=float, default=1.6); ap.add_argument('--min-side', type=int, default=64)
    ap.add_argument('--no-trt', action='store_true'); ap.add_argument('--out', default='bench_result.json')
    a = ap.parse_args()
    trt = not a.no_trt
    frames = frames_list(a.frames, a.n)
    H, W = frames[0].shape[:2]
    rect = lambda s: [int(np.ceil(H * s / max(H, W) / 32) * 32), int(np.ceil(W * s / max(H, W) / 32) * 32)]
    ms = []
    if a.mode == 'plain':
        m = load(a.weights, rect(a.imgsz), 1, trt)
        for i, im in enumerate(frames + frames[:20]):          # the first frames are warm up
            t0 = time.perf_counter()
            r = m.predict(im, imgsz=rect(a.imgsz), conf=0.001, iou=0.6, half=trt or True, verbose=False)[0]
            _ = r.boxes.xyxy.cpu().numpy()
            if i >= 20:
                ms.append((time.perf_counter() - t0) * 1000)
        res = stats(ms)
    else:
        m1 = load(a.s1, rect(a.s1_imgsz), 1, trt)
        m2 = load(a.s2, [a.crop, a.crop], 8, trt)
        ncr = []
        for i, im in enumerate(frames[:20] + frames):
            t0 = time.perf_counter()
            r1 = m1.predict(im, imgsz=rect(a.s1_imgsz), conf=0.02, iou=0.6, half=True, verbose=False)[0].boxes
            xywh = r1.xywh.cpu().numpy(); cf = r1.conf.cpu().numpy()
            sel = np.argsort(-cf)[:a.topk]
            sel = [k for k in sel if cf[k] >= a.t1]
            crops = [crop_square(im, xywh[k][0], xywh[k][1], max(a.scale * max(xywh[k][2], xywh[k][3]), a.min_side), a.crop) for k in sel]
            for s in range(0, len(crops), 8):
                chunk = crops[s:s + 8]
                chunk = chunk + [chunk[-1]] * (8 - len(chunk)) if trt else chunk
                for r2 in m2.predict(chunk, imgsz=a.crop, conf=0.01, iou=0.6, half=True, verbose=False):
                    _ = r2.boxes.xyxy.cpu().numpy()
            if i >= 20:
                ms.append((time.perf_counter() - t0) * 1000); ncr.append(len(crops))
        res = stats(ms, {'mean_crops': float(np.mean(ncr)), 'p99_crops': float(np.percentile(ncr, 99))})
    res.update({'mode': a.mode, 'tensorrt_fp16': trt, 'frame_hw': [H, W], 'args': vars(a)})
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'args'}, indent=1))


if __name__ == '__main__':
    main()
