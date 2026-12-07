"""(1) Accuracy of the cascade versus the number of stage-2 proposals K (beta fixed to the value chosen on the validation fold).
(2) Desktop GPU latency of plain 640, plain 960 and the cascade for several K (batch 1, fp16, includes NMS, includes cropping).
Writes results/topk_ablation.json and results/latency.json.   usage: python topk_latency.py [acc|lat|both]"""
import os, sys, json, time
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(__file__))
from ap_eval import evaluate
from predict_cache import load_gts
import cascade as C

R = C.R
LEDC = [5, 6, 7]
KS = (3, 5, 10, 20, 40)


def accuracy():
    res = {str(k): [] for k in KS}
    for t in range(5):
        files = [l.strip() for l in open(f"{C.D}/splits/fold{t}_test.txt") if l.strip()]
        gt = load_gts(files)
        beta = json.load(open(f"{R}/results/v2cascade_f{t}.json"))['beta']
        for k in KS:
            _, cp = C.run_cascade(t, f"{R}/runs/v2_base_f{t}/weights/best.pt", f"{R}/runs/s2v2_f{t}/weights/best.pt", files, beta=beta, topk=k)
            r = evaluate(cp, gt, LEDC)
            res[str(k)].append({'LED_AP50': float(np.mean([r[c]['AP50'] for c in LEDC])), **{f'AP50_{c}': r[c]['AP50'] for c in LEDC}})
            print('fold', t, 'K', k, round(res[str(k)][-1]['LED_AP50'], 3), flush=True)
    summ = {k: {'mean_LED_AP50': float(np.mean([x['LED_AP50'] for x in v])), 'per_fold': [x['LED_AP50'] for x in v]} for k, v in res.items()}
    json.dump(summ, open(f"{R}/results/topk_ablation.json", 'w'), indent=1)
    print({k: round(v['mean_LED_AP50'], 3) for k, v in summ.items()})


def latency(n=80):
    from ultralytics import YOLO
    t = 0
    allf = [l.strip() for l in open(f"{C.D}/splits/fold{t}_test.txt") if l.strip()]
    g_all = load_gts(allf)
    # frames that contain at least one traffic light (the frames on which the cascade actually has work to do)
    files = [p for p in allf if any(int(c) in (5, 6, 7, 9) for c in g_all[p][:, 0])][:n]
    imgs = [cv2.imread(p) for p in files]
    m640 = YOLO(f"{R}/runs/v2_base_f{t}/weights/best.pt"); m960 = YOLO(f"{R}/runs/v2_res960_f{t}/weights/best.pt")
    s2 = YOLO(f"{R}/runs/s2v2_f{t}/weights/best.pt")

    def timeit(fn, reps=1):
        for im in imgs[:10]:
            fn(im)                                       # warm-up
        ts = []
        for im in imgs:
            torch_sync()
            t0 = time.perf_counter(); fn(im); torch_sync(); ts.append((time.perf_counter() - t0) * 1000)
        return float(np.mean(ts)), float(np.std(ts))

    def torch_sync():
        import torch
        torch.cuda.synchronize()

    out = {'n_frames': len(imgs), 'gpu': 'RTX 3080 Ti, batch 1, fp16 (ms per frame)'}
    out['plain_640'] = timeit(lambda im: m640.predict(im, imgsz=640, conf=0.02, iou=0.6, half=True, verbose=False))
    out['plain_960'] = timeit(lambda im: m960.predict(im, imgsz=960, conf=0.02, iou=0.6, half=True, verbose=False))
    ncrops = {}
    for K in KS:
        cnt = []

        def casc(im, K=K):
            H, W = im.shape[:2]
            r = m640.predict(im, imgsz=640, conf=0.02, iou=0.6, half=True, verbose=False)[0]
            cls = r.boxes.cls.cpu().numpy().astype(int); cf = r.boxes.conf.cpu().numpy(); bx = r.boxes.xywhn.cpu().numpy()
            sel = np.where(np.isin(cls, [5, 6, 7, 9]))[0]
            sel = sel[np.argsort(-cf[sel])][:K]
            crops = [C.crop_square(im, bx[k][0] * W, bx[k][1] * H, C.side_for(bx[k][2] * W, bx[k][3] * H))[0] for k in sel]
            cnt.append(len(crops))
            if crops:
                s2.predict(crops, imgsz=C.CROP, conf=0.01, iou=0.6, half=True, verbose=False)
        cnt.clear()
        out[f'cascade_K{K}'] = timeit(casc)
        ncrops[K] = float(np.mean(cnt[-len(imgs):]))        # the last len(imgs) calls are the timed ones
    out['mean_crops_per_frame'] = ncrops
    json.dump(out, open(f"{R}/results/latency.json", 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    w = sys.argv[1] if len(sys.argv) > 1 else 'both'
    if w in ('acc', 'both'):
        accuracy()
    if w in ('lat', 'both'):
        latency()
