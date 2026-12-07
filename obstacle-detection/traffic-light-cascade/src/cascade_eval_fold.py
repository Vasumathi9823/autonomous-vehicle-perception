"""Evaluate the coarse to fine two stage detector for one fold with a given stage 1 and stage 2 run.  beta is chosen on the VALIDATION fold.
usage: python cascade_eval_fold.py TAG S1_RUN S2_RUN FOLD [variant]   -> results/preds_<TAG>_f<FOLD>.pkl and results/<TAG>_f<FOLD>.json
stage 1 test/validation proposals come from EffDet/results/s1cache_* (created on first use) when S1_RUN is the standard baseline."""
import os, sys, json, pickle
import numpy as np
R = r"<PROJECT_ROOT>\Revision_2026"
sys.path.insert(0, R + r"\EffDet\code"); sys.path.insert(0, R + r"\code")
from ultralytics import YOLO
from predict_cache import predict_list, load_gts
from ap_eval import evaluate
import cascade_variants as V

tag, s1run, s2run, t = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
cfg = V.VARIANTS[sys.argv[5]] if len(sys.argv) > 5 else {}
D = V.D
files = [l.strip() for l in open(f"{D}/splits/fold{t}_test.txt") if l.strip()]
vfiles = [l.strip() for l in open(f"{D}/splits/fold{t}_val.txt") if l.strip()]
s1w = f"{R}/runs/{s1run}/weights/best.pt"
if s1run == 'v2_base_f%d' % t:
    _, s1_test = V.s1_cache(t, 'test'); _, s1_val = V.s1_cache(t, 'val')
else:
    s1_size = int(os.environ.get('S1_IMGSZ', 640))          # network input of stage 1
    s1_test = predict_list(s1w, files, s1_size, conf=0.02, iou=0.6, multi_label=False)
    s1_val = predict_list(s1w, vfiles, s1_size, conf=0.02, iou=0.6, multi_label=False)
crops_per_frame = float(np.mean([min(int(np.isin(s1_test[p][0], cfg.get('classes', [5, 6, 7, 9])).sum()), cfg.get('topk', 40)) for p in files]))
m2 =YOLO(f"{R}/runs/{s2run}/weights/best.pt")
gt, vgt = load_gts(files), load_gts(vfiles)
mean = lambda e: float(np.mean([e[c]['AP50'] for c in (5, 6, 7)]))
best_b, best_v = None, -1
for b in (0.0, 0.5, 1.0):
    v = mean(evaluate(V.run(vfiles, s1_val, m2, cfg, beta=b), vgt, [5, 6, 7]))
    if v > best_v:
        best_b, best_v = b, v
pr = V.run(files, s1_test, m2, cfg, beta=best_b)
pickle.dump(pr, open(f"{R}/results/preds_{tag}_f{t}.pkl", 'wb'))
e = evaluate(pr, gt, [5, 6, 7])
json.dump({'beta': best_b, 'val_led_ap50': best_v, 'test_led_ap50': mean(e), 'cfg': cfg, 'crops_per_frame': crops_per_frame, 'n_test_frames': len(files)}, open(f"{R}/results/{tag}_f{t}.json", 'w'))
print(tag, 'fold', t, 'beta', best_b, 'val %.3f test %.3f' % (best_v, mean(e)), flush=True)
