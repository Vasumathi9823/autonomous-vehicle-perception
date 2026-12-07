"""Standalone demo of the two stage cascade: reads a folder of frames and writes an annotated GIF.

usage:
  python demo_cascade.py --frames ../../scaled-testbed/sample-frames --out demo.gif                 (testbed preset, 10 DEFT classes, stage 1 at 320 px)
  python demo_cascade.py --preset bstld --frames my_bstld_frames --out bstld.gif                     (BSTLD preset, stage 1 at 640 px)

Stage 1 runs on the frame resized to --s1 pixels (long side). The top K proposals with score >= t1 are cut from the FULL RESOLUTION frame
as square crops of side max(1.6 * h, 64), resized to 160 x 160 and read by stage 2. Fused score s = s2 * s1 ** beta, class wise NMS at IoU 0.5.
Display threshold 0.30 on the fused score. Illustration only, not a benchmark. Needs: ultralytics, torch, torchvision, opencv-python, pillow.
"""
import argparse, glob, os
import numpy as np, cv2, torch, torchvision
from PIL import Image
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, '..', 'weights')
COL = {'red': (60, 60, 235), 'green': (80, 200, 60), 'yellow': (30, 210, 250), 'off': (170, 170, 170),
       'red-light': (60, 60, 235), 'green-light': (80, 200, 60), 'yellow-light': (30, 210, 250)}
PRESET = {'testbed': dict(s1='v3_n320.pt', s2='v3s2s16.pt', size=320, prop={5, 6, 7, 9}),
          'bstld': dict(s1='bstld_n640.pt', s2='bstld_s2s16.pt', size=640, prop=None)}


def rect(H, W, s):
    return [int(np.ceil(H * s / max(H, W) / 32) * 32), int(np.ceil(W * s / max(H, W) / 32) * 32)]


def crop_square(img, cx, cy, side, out=160):
    H, W = img.shape[:2]
    x0, y0, s = int(round(cx - side / 2)), int(round(cy - side / 2)), max(int(round(side)), 4)
    patch = np.full((s, s, 3), 114, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    if sx1 > sx0 and sy1 > sy0:
        patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return cv2.resize(patch, (out, out), interpolation=cv2.INTER_AREA if s > out else cv2.INTER_LINEAR), (x0, y0, s)


def cascade(m1, m2, im, size, prop_cls, topk=20, t1=0.02, beta=0.5, device=None):
    H, W = im.shape[:2]
    b = m1.predict(im, imgsz=rect(H, W, size), conf=t1, iou=0.6, agnostic_nms=True, half=device is not None, device=device, verbose=False)[0].boxes
    xywh, cf, cl1 = b.xywh.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)
    keep = [k for k in np.argsort(-cf) if prop_cls is None or cl1[k] in prop_cls][:topk]
    crops, meta = [], []
    for k in keep:
        cx, cy, w, h = xywh[k]
        c, (x0, y0, s) = crop_square(im, cx, cy, max(1.6 * max(w, h), 64))
        crops.append(c); meta.append((x0, y0, s, cf[k]))
    bx, cl, sc = [], [], []
    for s0 in range(0, len(crops), 8):
        for (x0, y0, s, s1), r in zip(meta[s0:s0 + 8], m2.predict(crops[s0:s0 + 8], imgsz=160, conf=0.01, iou=0.6, half=device is not None, device=device, verbose=False)):
            if len(r.boxes):
                xy = r.boxes.xyxy.cpu().numpy() * (s / 160.0)
                xy[:, [0, 2]] += x0; xy[:, [1, 3]] += y0
                bx.append(xy); cl.append(r.boxes.cls.cpu().numpy().astype(int)); sc.append(r.boxes.conf.cpu().numpy() * s1 ** beta)
    if not bx:
        return np.zeros((0, 4)), np.zeros(0, int), np.zeros(0)
    bx, cl, sc = np.concatenate(bx), np.concatenate(cl), np.concatenate(sc)
    k = torchvision.ops.batched_nms(torch.from_numpy(bx).float(), torch.from_numpy(sc).float(), torch.from_numpy(cl).long(), 0.5).numpy()
    return bx[k], cl[k], sc[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', required=True, help='folder with .jpg or .png frames, sorted by name')
    ap.add_argument('--out', default='demo.gif')
    ap.add_argument('--preset', choices=list(PRESET), default='testbed')
    ap.add_argument('--weights', default=WEIGHTS)
    ap.add_argument('--thr', type=float, default=0.30)
    ap.add_argument('--width', type=int, default=720, help='width of the GIF')
    ap.add_argument('--fps', type=float, default=4)
    ap.add_argument('--max-frames', type=int, default=40)
    a = ap.parse_args()
    P = PRESET[a.preset]
    device = 0 if torch.cuda.is_available() else None
    m1, m2 = YOLO(os.path.join(a.weights, P['s1'])), YOLO(os.path.join(a.weights, P['s2']))
    files = sorted(glob.glob(os.path.join(a.frames, '*.jpg')) + glob.glob(os.path.join(a.frames, '*.png')))[:a.max_frames]
    if not files:
        raise SystemExit('no frames found in ' + a.frames)
    frames = []
    for f in files:
        im = cv2.imread(f)
        bx, cl, sc = cascade(m1, m2, im, P['size'], P['prop'], device=device)
        for k in np.argsort(-sc):
            if sc[k] < a.thr:
                continue
            name = m2.names[cl[k]]
            x0, y0, x1, y1 = bx[k]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            hw, hh = max((x1 - x0) / 2, 8) + 5, max((y1 - y0) / 2, 8) + 5
            col = COL.get(name, (200, 200, 200))
            cv2.rectangle(im, (int(cx - hw), int(cy - hh)), (int(cx + hw), int(cy + hh)), col, 3, cv2.LINE_AA)
            cv2.putText(im, f'{name} {sc[k]:.2f}', (int(cx - hw), int(cy - hh) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
        im = cv2.resize(im, (a.width, int(im.shape[0] * a.width / im.shape[1])), interpolation=cv2.INTER_AREA)
        frames.append(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).convert('P', palette=Image.ADAPTIVE, colors=64))
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
    print('wrote', a.out, len(frames), 'frames')


if __name__ == '__main__':
    main()
