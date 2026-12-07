"""Capture the validator's own post-NMS predictions and compare them with predict_cache predictions image by image."""
import os, sys, pickle
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("WANDB_DISABLED", "true")
import numpy as np, torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import val as detval
from ultralytics.utils import ops
from predict_cache import predict_list, load_gts
from ap_eval import evaluate
import cascade as C

t = 0
w = f"{C.R}/runs/v2_base_f{t}/weights/best.pt"
files = [l.strip() for l in open(f"{C.D}/splits/fold{t}_test.txt") if l.strip()]
gt = load_gts(files)
cap = {}
orig = detval.DetectionValidator.update_metrics


def patched(self, preds, batch):
    for si, pred in enumerate(preds):
        p = pred
        if isinstance(p, dict):
            bb, cf, cl = p['bboxes'], p['conf'], p['cls']
            pn = torch.cat([bb, cf[:, None], cl[:, None]], 1)
        else:
            pn = p
        f = batch['im_file'][si]
        h0, w0 = batch['ori_shape'][si]
        shape = batch['img'].shape[2:]
        b = pn[:, :4].clone().float()
        b = ops.scale_boxes(shape, b, (h0, w0), ratio_pad=batch['ratio_pad'][si]).cpu().numpy() if 'ratio_pad' in batch else b.cpu().numpy()
        xywhn = np.stack([(b[:, 0] + b[:, 2]) / 2 / w0, (b[:, 1] + b[:, 3]) / 2 / h0, (b[:, 2] - b[:, 0]) / w0, (b[:, 3] - b[:, 1]) / h0], 1) if len(b) else np.zeros((0, 4))
        cap[f.replace('\\', '/')] = (pn[:, 5].cpu().numpy().astype(int), pn[:, 4].float().cpu().numpy(), xywhn, tuple(shape), (h0, w0))
    return orig(self, preds, batch)


detval.DetectionValidator.update_metrics = patched
m = YOLO(w)
r = m.val(data=f"{C.D}/splits/fold{t}.yaml", split='test', imgsz=640, conf=0.001, iou=0.6, verbose=False, plots=False, workers=0, batch=16,
          project=f"{C.R}/runs/_eval", name='dbg2', exist_ok=True)
print('captured', len(cap), 'validator input shapes:', sorted({v[3] for v in cap.values()}), 'orig', sorted({v[4] for v in cap.values()}))
preds_v = {}
for f in files:
    k = f.replace('\\', '/')
    c, cf, bx, _, _ = cap[k]
    preds_v[f] = (c, cf, bx)
res = evaluate(preds_v, gt, [5, 6, 7])
print('MY evaluator on VALIDATOR predictions:', [round(res[c]['AP50'], 3) for c in (5, 6, 7)])
mine = predict_list(w, files, 640, conf=0.001, iou=0.6)
res2 = evaluate(mine, gt, [5, 6, 7])
print('MY evaluator on MY predictions       :', [round(res2[c]['AP50'], 3) for c in (5, 6, 7)])
# compare green predictions
d = []
for f in files:
    for name, P in (('val', preds_v), ('mine', mine)):
        pass
nv = sum(int((preds_v[f][0] == 6).sum()) for f in files); nm = sum(int((mine[f][0] == 6).sum()) for f in files)
print('n green preds  validator', nv, ' mine', nm)
tv = [preds_v[f][1][preds_v[f][0] == 6].max() if (preds_v[f][0] == 6).any() else 0 for f in files]
tm = [mine[f][1][mine[f][0] == 6].max() if (mine[f][0] == 6).any() else 0 for f in files]
print('mean max-green-conf validator %.4f mine %.4f; corr %.3f' % (np.mean(tv), np.mean(tm), np.corrcoef(tv, tm)[0, 1]))

# ---- extra: TP bookkeeping of my matcher on the validator's own predictions
from ap_eval import iou_mat
for c, n in ((5, 'red'), (6, 'green'), (7, 'yellow')):
    tps = []; confs = []; ngt = 0
    for f in files:
        g = gt[f]; g = g[g[:, 0] == c]; ngt += len(g)
        pc, pf, pb = preds_v[f]
        sel = np.where(pc == c)[0]
        for k in sel:
            ok = False
            if len(g):
                ok = bool((iou_mat(g[:, 1:], pb[k:k + 1])[:, 0] >= 0.5).any())   # any-GT match (upper bound, ignores one-to-one)
            tps.append(ok); confs.append(pf[k])
    tps = np.array(tps); confs = np.array(confs)
    print(n, 'my any-GT TP@0.5 among validator preds:', int(tps.sum()), 'of', len(tps), 'nGT', ngt)

import pooled_eval as P
for c, n in ((5, 'red'), (6, 'green'), (7, 'yellow')):
    ngt_, di, dc, dt = P.match_records(preds_v, gt, files, c, 0.5)
    print(n, 'MY one-to-one TP@0.5 on validator preds:', int(dt.sum()), 'of', len(dt), '| AP', round(P.weighted_ap((ngt_, di, dc, dt), np.ones(len(files))), 3), '| TP conf sorted desc:', np.round(np.sort(dc[dt])[::-1][:12], 3))

ngt_, di, dc, dt = P.match_records(preds_v, gt, files, 6, 0.5)
print('GREEN mine: first 20 flags', dt[:20].astype(int), 'conf', np.round(dc[:20], 3), 'ngt', int(ngt_.sum()), 'n det', len(dt))
