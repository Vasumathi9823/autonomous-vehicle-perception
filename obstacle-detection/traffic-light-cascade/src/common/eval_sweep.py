"""Evaluate one trained model on a test set at several inference resolutions (controlled object-size sweep).
Object pixel size at inference = original size * imgsz / long_side.
usage: python eval_sweep.py NAME WEIGHTS DATA_YAML LONG_SIDE imgsz1 imgsz2 ...
"""
import os, sys, json
os.environ.setdefault("WANDB_DISABLED", "true")
from ultralytics import YOLO
R = r"<PROJECT_ROOT>\Revision_2026"
name, weights, data, long_side = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
sizes = list(map(int, sys.argv[5:]))
m = YOLO(weights)
out = []
for s in sizes:
    r = m.val(data=data, split='test', imgsz=s, conf=0.001, iou=0.6, verbose=False, plots=False,
              project=f"{R}/runs/_eval", name=f"{name}_sweep{s}", exist_ok=True)
    d = {'imgsz': s, 'scale': s / long_side, 'mAP50': float(r.box.map50), 'mAP50_95': float(r.box.map)}
    for i, c in enumerate(r.box.ap_class_index):
        d[f'AP50_{r.names[c]}'] = float(r.box.ap50[i])
    out.append(d)
    print(d, flush=True)
json.dump(out, open(f"{R}/results/sweep_{name}.json", 'w'), indent=1)
