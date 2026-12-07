"""Why does my evaluator read lower than model.val() for LED classes?  Compare variants on fold 0."""
import os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("WANDB_DISABLED", "true")
import numpy as np
from ultralytics import YOLO
from predict_cache import predict_list, load_gts
from ap_eval import evaluate
import cascade as C

t = 0
w = f"{C.R}/runs/v2_base_f{t}/weights/best.pt"
files = [l.strip() for l in open(f"{C.D}/splits/fold{t}_test.txt") if l.strip()]
gt = load_gts(files)
print('n files', len(files), 'n gt LED', {c: int(sum((g[:, 0] == c).sum() for g in gt.values())) for c in (5, 6, 7)})
m = YOLO(w)
for iou in (0.6, 0.7):
    r = m.val(data=f"{C.D}/splits/fold{t}.yaml", split='test', imgsz=640, conf=0.001, iou=iou, verbose=False, plots=False, workers=0, batch=16,
              project=f"{C.R}/runs/_eval", name='dbg', exist_ok=True)
    b = r.box
    ap = {r.names[c]: round(float(b.ap50[i]), 3) for i, c in enumerate(b.ap_class_index)}
    print('Ultralytics val iou', iou, {k: ap[k] for k in ('red-light', 'green-light', 'yellow-light')}, 'nGT per class in val:', dict(zip([r.names[c] for c in b.ap_class_index], [int(x) for x in r.nt_per_class[b.ap_class_index]]))
          if hasattr(r, 'nt_per_class') else '')
for iou in (0.6, 0.7):
    for ml in (True, False):
        pr = predict_list(w, files, 640, conf=0.001, iou=iou, multi_label=ml)
        res = evaluate(pr, gt, [5, 6, 7])
        print('mine iou', iou, 'multi_label', ml, [round(res[c]['AP50'], 3) for c in (5, 6, 7)])
