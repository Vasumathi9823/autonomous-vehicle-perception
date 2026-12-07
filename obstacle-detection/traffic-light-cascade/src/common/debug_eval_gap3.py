"""Compare TP bookkeeping of the validator with my matcher for the green class on fold 0."""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("WANDB_DISABLED", "true")
import numpy as np, torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import val as detval
from predict_cache import load_gts
import cascade as C
from ap_eval import iou_mat

t = 0
w = f"{C.R}/runs/v2_base_f{t}/weights/best.pt"
files = [l.strip() for l in open(f"{C.D}/splits/fold{t}_test.txt") if l.strip()]
gt = load_gts(files)
keep = {}
orig = detval.DetectionValidator.update_metrics
orig_gs = detval.DetectionValidator.get_stats


def gs(self):
    keep['stats'] = {k: np.concatenate(v, 0) if isinstance(v, list) and len(v) else v for k, v in self.metrics.stats.items()}
    return orig_gs(self)


detval.DetectionValidator.get_stats = gs
m = YOLO(w)
r = m.val(data=f"{C.D}/splits/fold{t}.yaml", split='test', imgsz=640, conf=0.001, iou=0.6, verbose=False, plots=False, workers=0, batch=16,
          project=f"{C.R}/runs/_eval", name='dbg3', exist_ok=True)
st = keep['stats']
print({k: getattr(v, 'shape', None) for k, v in st.items()})
tp, conf, pc, tc = st['tp'], st['conf'], st['pred_cls'], st['target_cls']
for c, n in ((5, 'red'), (6, 'green'), (7, 'yellow')):
    sel = pc == c
    print(n, 'n preds', int(sel.sum()), 'TP@0.5', int(tp[sel, 0].sum()), 'n GT (target_cls)', int((tc == c).sum()), 'max conf of TPs', float(conf[sel][tp[sel, 0]].max()) if tp[sel, 0].any() else None)
# my matcher on the same GT
from ap_eval import ap_class

from ultralytics.utils.metrics import ap_per_class, compute_ap
out = ap_per_class(tp, conf, pc, tc, plot=False)
print('ap_per_class keys', len(out))
ap_all = out[5]; ap_cls = out[6]
for c, n in ((5, 'red'), (6, 'green'), (7, 'yellow')):
    i = list(ap_cls).index(c)
    print(n, 'ap_per_class AP50 on validator stats:', round(float(ap_all[i, 0]), 3))
    sel = pc == c
    o = np.argsort(-conf[sel]); t_ = tp[sel, 0][o]; ntg = (tc == c).sum()
    tpc = np.cumsum(t_); fpc = np.cumsum(~t_)
    ap, _, _ = compute_ap(tpc / ntg, tpc / (tpc + fpc))
    print(n, 'my compute_ap on same stats:', round(float(ap), 3), '| first 15 flags:', t_[:15].astype(int), '| n', len(t_), 'TPs', int(t_.sum()))
