"""Inference identical to the Ultralytics validator (fp16, min-rect letterbox, multi-label NMS) but returning raw detections,
so that any pipeline (decision analysis, cascades) is scored with the same detections as model.val().
usage: python predict_cache.py TAG RUN_PREFIX [imgsz]    (expects runs/<RUN_PREFIX>_f{t}/weights/best.pt for t=0..4)
Saves results/preds_<TAG>_f{t}.pkl : {image_path: (cls, conf, xywhn)}"""
import os, sys, pickle, collections
import numpy as np
os.environ.setdefault("WANDB_DISABLED", "true")
R = r"<PROJECT_ROOT>\Revision_2026"
D = R + r"\data\deft_clean"
_MODELS = {}


def _net(weights):
    import torch
    from ultralytics import YOLO
    if weights not in _MODELS:
        m = YOLO(weights)
        net = m.model.fuse().cuda().half().eval()
        _MODELS[weights] = net
    return _MODELS[weights]


def predict_arrays(weights, imgs, imgsz=640, conf=0.001, iou=0.6, max_det=300, multi_label=True, batch=32):
    """imgs: list of BGR uint8 arrays. Returns list of (cls, conf, xywhn)."""
    import torch, cv2
    from ultralytics.utils import nms, ops
    from ultralytics.data.augment import LetterBox
    net = _net(weights)
    lb = LetterBox((imgsz, imgsz), auto=True, stride=32)
    out = [None] * len(imgs)
    groups = collections.defaultdict(list)
    prep = []
    import math
    for i, im in enumerate(imgs):
        # replicate Ultralytics load_image(): long side -> imgsz with INTER_AREA when shrinking (LetterBox alone would use
        # INTER_LINEAR, which aliases a 3x downsample and removes the tiny LED structure the model was trained to see)
        h0_, w0_ = im.shape[:2]
        r = imgsz / max(h0_, w0_)
        if r != 1:
            im = cv2.resize(im, (min(math.ceil(w0_ * r), imgsz), min(math.ceil(h0_ * r), imgsz)),
                            interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        x = lb(image=im)
        prep.append(x)
        groups[x.shape[:2] + im.shape[:2]].append(i)
    for key, idx in groups.items():
        for s in range(0, len(idx), batch):
            ch = idx[s:s + batch]
            x = np.stack([prep[i][..., ::-1].transpose(2, 0, 1) for i in ch]).astype(np.float32) / 255.0
            x = torch.from_numpy(np.ascontiguousarray(x)).cuda().half()
            with torch.no_grad():
                p = net(x)
            p = p[0] if isinstance(p, (list, tuple)) else p
            res = nms.non_max_suppression(p, conf, iou, nc=0, multi_label=multi_label, max_det=max_det)
            for j, r in zip(ch, res):
                h0, w0 = imgs[j].shape[:2]
                b = r[:, :4].clone()
                b = ops.scale_boxes(prep[j].shape[:2], b, (h0, w0)).float().cpu().numpy()
                xywhn = np.stack([(b[:, 0] + b[:, 2]) / 2 / w0, (b[:, 1] + b[:, 3]) / 2 / h0,
                                  (b[:, 2] - b[:, 0]) / w0, (b[:, 3] - b[:, 1]) / h0], 1) if len(b) else np.zeros((0, 4))
                out[j] = (r[:, 5].cpu().numpy().astype(int), r[:, 4].float().cpu().numpy(), xywhn)
    return out


def predict_list(weights, files, imgsz=640, conf=0.001, **kw):
    import cv2
    out = {}
    for i in range(0, len(files), 64):
        ch = files[i:i + 64]
        ims = [cv2.imread(p) for p in ch]
        for p, r in zip(ch, predict_arrays(weights, ims, imgsz, conf, **kw)):
            out[p] = r
    return out


def load_gts(files):
    g = {}
    for p in files:
        lp = p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
        g[p] = np.array([list(map(float, l.split())) for l in open(lp) if l.strip()]).reshape(-1, 5)
    return g


if __name__ == '__main__':
    tag, prefix = sys.argv[1], sys.argv[2]
    imgsz = int(sys.argv[3]) if len(sys.argv) > 3 else 640
    for t in range(5):
        w = f"{R}/runs/{prefix}_f{t}/weights/best.pt"
        if not os.path.exists(w):
            print('missing', w); continue
        files = [l.strip() for l in open(f"{D}/splits/fold{t}_test.txt") if l.strip()]
        pr = predict_list(w, files, imgsz)
        pickle.dump(pr, open(f"{R}/results/preds_{tag}_f{t}.pkl", 'wb'))
        print(tag, t, len(pr), 'frames cached')
