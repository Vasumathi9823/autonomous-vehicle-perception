"""GPU resident coarse to fine two stage detector for low latency.

The original research implementation crops on the CPU with OpenCV and calls Ultralytics twice per frame.  Here the frame is uploaded once,
stage 1 runs on a shrunk copy, proposals are cut from the full resolution frame on the GPU with roi_align, and all crops go through
stage 2 as ONE batch.  Stage 2 is skipped when stage 1 has no proposal.
usage (self test): python fast_cascade.py FOLD [split]    -> compares accuracy with the OpenCV pipeline and measures latency
"""
import os, sys, time, math, json
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import roi_align, nms as tv_nms
R = r"<PROJECT_ROOT>\Revision_2026"
sys.path.insert(0, R + r"\code")
os.environ.setdefault("WANDB_DISABLED", "true")


def load_net(weights, half=True):
    from ultralytics import YOLO
    net = YOLO(weights).model.fuse().cuda().eval()
    return net.half() if half else net


def decode(pred, conf, iou, classes=None, max_det=100):
    """pred [B, 4+nc, N] (xywh in input px) -> list of (xyxy, conf, cls) after class aware NMS."""
    out = []
    for p in pred:
        p = p.T                                   # [N, 4+nc]
        sc, cl = p[:, 4:].max(1)                  # single label per anchor (as multi_label=False)
        k = sc > conf
        if classes is not None:
            k &= torch.isin(cl, classes)
        p, sc, cl = p[k], sc[k], cl[k]
        if not len(sc):
            out.append((p[:, :4], sc, cl)); continue
        xyxy = torch.cat([p[:, :2] - p[:, 2:4] / 2, p[:, :2] + p[:, 2:4] / 2], 1)
        keep = tv_nms(xyxy + cl[:, None].float() * 8192, sc, iou)[:max_det]
        out.append((xyxy[keep], sc[keep], cl[keep]))
    return out


class FastCascade:
    def __init__(self, s1_weights, s2_weights, imgsz1=640, crop=160, scale=1.6, min_side=64, topk=8, s1_conf=0.02, s2_conf=0.01, beta=0.5, half=True):
        self.s1, self.s2 = load_net(s1_weights, half), load_net(s2_weights, half)
        self.half, self.imgsz1, self.crop, self.scale, self.min_side = half, imgsz1, crop, scale, min_side
        self.topk, self.s1_conf, self.s2_conf, self.beta = topk, s1_conf, s2_conf, beta
        self.dt = torch.float16 if half else torch.float32
        self.prop_cls = torch.tensor([5, 6, 7, 9], device='cuda')

    @torch.no_grad()
    def __call__(self, frame_bgr):
        """frame_bgr: HxWx3 uint8 numpy array (the camera frame).  Returns (cls 5..7, conf, xywhn) arrays for the LED states."""
        H, W = frame_bgr.shape[:2]
        x = torch.from_numpy(frame_bgr).cuda(non_blocking=True)                       # upload once (uint8)
        img = x.permute(2, 0, 1)[[2, 1, 0]].to(self.dt).div_(255.0)[None]            # RGB 1x3xHxW in [0,1]
        r = self.imgsz1 / max(H, W)
        h1, w1 = min(math.ceil(H * r), self.imgsz1), min(math.ceil(W * r), self.imgsz1)
        small = F.interpolate(img, size=(h1, w1), mode='area' if r < 1 else 'bilinear')
        ph, pw = (math.ceil(h1 / 32) * 32 - h1), (math.ceil(w1 / 32) * 32 - w1)       # min-rectangle letterbox, stride 32
        inp = F.pad(small, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), value=114 / 255.0)
        p1 = self.s1(inp)
        p1 = p1[0] if isinstance(p1, (list, tuple)) else p1
        bx, sc, cl = decode(p1.float(), self.s1_conf, 0.6, self.prop_cls)[0]
        empty = (np.zeros(0, int), np.zeros(0), np.zeros((0, 4)))
        if not len(sc):
            return empty
        o = torch.argsort(-sc)[:self.topk]
        bx, sc = bx[o], sc[o]
        # proposal boxes back to frame pixels
        bx = (bx - torch.tensor([pw // 2, ph // 2, pw // 2, ph // 2], device='cuda')) / r
        cx, cy = (bx[:, 0] + bx[:, 2]) / 2, (bx[:, 1] + bx[:, 3]) / 2
        side = torch.clamp(self.scale * torch.maximum(bx[:, 2] - bx[:, 0], bx[:, 3] - bx[:, 1]), min=self.min_side)
        m = int(side.max().item() / 2) + 2
        padded = F.pad(img, (m, m, m, m), value=114 / 255.0)
        rois = torch.stack([torch.zeros_like(cx), cx - side / 2 + m, cy - side / 2 + m, cx + side / 2 + m, cy + side / 2 + m], 1)
        crops = roi_align(padded.float(), rois.float(), (self.crop, self.crop), spatial_scale=1.0, sampling_ratio=2, aligned=True).to(self.dt)
        p2 = self.s2(crops)
        p2 = p2[0] if isinstance(p2, (list, tuple)) else p2
        res = decode(p2.float(), self.s2_conf, 0.6)
        ob, oc, ocl = [], [], []
        for (b, s, c), cxk, cyk, sk, s1c in zip(res, cx, cy, side, sc):
            if not len(s):
                continue
            b = b / self.crop                                                         # fraction of the crop
            xyxy = torch.stack([cxk - sk / 2 + b[:, 0] * sk, cyk - sk / 2 + b[:, 1] * sk, cxk - sk / 2 + b[:, 2] * sk, cyk - sk / 2 + b[:, 3] * sk], 1)
            ob.append(xyxy); oc.append(s * s1c ** self.beta); ocl.append(c)
        if not ob:
            return empty
        ob, oc, ocl = torch.cat(ob), torch.cat(oc), torch.cat(ocl)
        keep = tv_nms(ob + ocl[:, None].float() * 8192, oc, 0.5)
        ob, oc, ocl = ob[keep].cpu().numpy(), oc[keep].cpu().numpy(), ocl[keep].cpu().numpy()
        xywhn = np.stack([(ob[:, 0] + ob[:, 2]) / 2 / W, (ob[:, 1] + ob[:, 3]) / 2 / H, (ob[:, 2] - ob[:, 0]) / W, (ob[:, 3] - ob[:, 1]) / H], 1)
        return ocl + 5, oc, xywhn


if __name__ == '__main__':
    import cv2
    from ap_eval import evaluate
    from predict_cache import load_gts
    D = R + r"\data\deft_v2"
    t = int(sys.argv[1]); split = sys.argv[2] if len(sys.argv) > 2 else 'val'
    files = [l.strip() for l in open(f"{D}/splits/fold{t}_{split}.txt") if l.strip()]
    fc = FastCascade(f"{R}/runs/v2_base_f{t}/weights/best.pt", f"{R}/runs/s2v2_f{t}/weights/best.pt")
    imgs = [cv2.imread(p) for p in files]
    for im in imgs[:5]:
        fc(im)                                                                        # warm up
    torch.cuda.synchronize()
    preds, lat = {}, []
    for p, im in zip(files, imgs):
        t0 = time.perf_counter(); out = fc(im); torch.cuda.synchronize(); lat.append((time.perf_counter() - t0) * 1000)
        preds[p] = out
    gts = load_gts(files)
    e = evaluate(preds, gts, [5, 6, 7])
    print(f'fold {t} {split}: LED AP50 {np.mean([e[c]["AP50"] for c in (5, 6, 7)]):.4f}  AP50:95 {np.mean([e[c]["AP50_95"] for c in (5, 6, 7)]):.4f}  '
          f'latency median {np.median(lat):.1f} ms  mean {np.mean(lat):.1f} ms  p95 {np.percentile(lat, 95):.1f} ms  (incl. frame upload)')
