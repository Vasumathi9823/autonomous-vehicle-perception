"""Label audit at 150 epochs: score the detector trained on the ORIGINAL labels (fold k) against the audited DEFT-v3 labels
of the same test frames.  usage: python eval_audit_e150.py FOLD   -> results/v1onv3_e150_f<FOLD>.json"""
import os, sys, json
os.environ.setdefault("WANDB_DISABLED", "true")
from ultralytics import YOLO

R = r"<PROJECT_ROOT>\Revision_2026"
t = int(sys.argv[1])
m = YOLO(f"{R}/runs/base_y11n_f{t}_e150/weights/best.pt")
r = m.val(data=f"{R}/data/deft_v3/splits/fold{t}.yaml", split='test', imgsz=640, conf=0.001, iou=0.6, verbose=False,
          plots=False, workers=0, batch=16, project=f"{R}/runs/_eval", name=f"v1onv3_e150_f{t}", exist_ok=True)
b = r.box
d = {'mAP50': float(b.map50), 'mAP50_95': float(b.map), 'P': float(b.mp), 'R': float(b.mr)}
for i, c in enumerate(b.ap_class_index):
    d[f'AP50_{r.names[c]}'] = float(b.ap50[i])
    d[f'AP50_95_{r.names[c]}'] = float(b.all_ap[i].mean())
json.dump({'name': f'v1onv3_e150_f{t}', 'test': d}, open(f"{R}/results/v1onv3_e150_f{t}.json", 'w'), indent=1)
print('fold', t, 'mAP50 %.3f' % d['mAP50'])
