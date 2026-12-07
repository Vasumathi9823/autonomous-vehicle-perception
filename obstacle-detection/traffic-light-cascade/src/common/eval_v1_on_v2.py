"""Evaluate detectors trained on the ORIGINAL (corrupted-label) folds against the provenance-corrected test labels of the same folds."""
import os, json, sys
os.environ.setdefault("WANDB_DISABLED", "true")
from ultralytics import YOLO
R = r"<PROJECT_ROOT>\Revision_2026"
for t in range(5):
    out = f"{R}/results/v1onv2_f{t}.json"
    if os.path.exists(out):
        continue
    m = YOLO(f"{R}/runs/base_y11n_f{t}/weights/best.pt")
    r = m.val(data=f"{R}/data/deft_v2/splits/fold{t}.yaml", split='test', imgsz=640, conf=0.001, iou=0.6, verbose=False,
              plots=False, workers=0, batch=16, project=f"{R}/runs/_eval", name=f"v1onv2_f{t}", exist_ok=True)
    b = r.box
    d = {'mAP50': float(b.map50), 'mAP50_95': float(b.map), 'P': float(b.mp), 'R': float(b.mr)}
    for i, c in enumerate(b.ap_class_index):
        d[f'AP50_{r.names[c]}'] = float(b.ap50[i]); d[f'AP50_95_{r.names[c]}'] = float(b.all_ap[i].mean())
    json.dump({'name': f'v1onv2_f{t}', 'test': d}, open(out, 'w'), indent=1)
    print(t, {k: round(v, 3) for k, v in d.items() if k in ('mAP50', 'AP50_red-light', 'AP50_green-light', 'AP50_yellow-light')})
