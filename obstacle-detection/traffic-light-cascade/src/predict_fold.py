"""Cache full frame test predictions of a plain detector for one fold of the corrected DEFT-v2 data.
usage: python predict_fold.py TAG RUN_NAME IMGSZ FOLD     -> results/preds_<TAG>_f<FOLD>.pkl   (same inference path as the main study)"""
import os, sys, pickle
import numpy as np
R = r"<PROJECT_ROOT>\Revision_2026"
sys.path.insert(0, R + r"\code")
from predict_cache import predict_list, load_gts
from ap_eval import evaluate

tag, run, imgsz, t = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
D = R + "/data/" + os.environ.get("DEFT_DS", "deft_v2")
files = [l.strip() for l in open(f"{D}/splits/fold{t}_test.txt") if l.strip()]
w = f"{R}/runs/{run}/weights/best.pt"
assert os.path.exists(w), w
from ultralytics import YOLO
head = YOLO(w).model.model[-1]
if getattr(head, 'end2end', False):
    # NMS-free heads (YOLOv10, YOLO26) return a final top-k list, so the generic NMS path cannot be used. The image is shrunk with INTER_AREA
    # (as in the validator) before the official predictor, which then does not resize again.
    import cv2, math
    m = YOLO(w); pr = {}
    for p_ in files:
        im = cv2.imread(p_); h0, w0 = im.shape[:2]; r = imgsz / max(h0, w0)
        if r != 1:
            im = cv2.resize(im, (min(math.ceil(w0 * r), imgsz), min(math.ceil(h0 * r), imgsz)), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        b = m.predict(im, imgsz=imgsz, conf=0.001, iou=0.6, max_det=300, verbose=False, half=True)[0].boxes
        pr[p_] = (b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy(), b.xywhn.cpu().numpy())
else:
    pr = predict_list(w, files, imgsz)
pickle.dump(pr, open(f"{R}/results/preds_{tag}_f{t}.pkl", 'wb'))
e = evaluate(pr, load_gts(files), [5, 6, 7])
print(tag, 'fold', t, 'frames', len(pr), 'LED AP50 %.3f AP50:95 %.3f' % (np.mean([e[c]['AP50'] for c in (5, 6, 7)]), np.mean([e[c]['AP50_95'] for c in (5, 6, 7)])), flush=True)
