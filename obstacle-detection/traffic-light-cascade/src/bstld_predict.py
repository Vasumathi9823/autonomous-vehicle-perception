"""Cache and score full frame predictions of a plain detector on BSTLD (val or official test).
usage: python bstld_predict.py TAG RUN_NAME IMGSZ [split=test]   -> results/bstld_<TAG>_<split>.pkl and EffDet/results/bstld_<TAG>_<split>.json
Metrics follow the BSTLD literature: AP at IoU 0.5 for red (stop), green (go), yellow (warning), off; mAP over the four classes,
mAP over the three light states, and the class-frequency weighted mAP.  Same evaluator as the DEFT study (Ultralytics-equivalent matching)."""
import os, sys, pickle, json, glob
import numpy as np
R = "<PROJECT_ROOT>/Revision_2026"
sys.path.insert(0, R + "/code")
from predict_cache import predict_list, load_gts
from ap_eval import evaluate

NAMES = ['red', 'green', 'yellow', 'off']


def score(pr, files):
    g = load_gts(files)
    e = evaluate(pr, g, [0, 1, 2, 3])
    n = np.array([sum((v[:, 0] == c).sum() for v in g.values()) for c in range(4)], float)
    ap = np.array([e[c]['AP50'] for c in range(4)]); ap95 = np.array([e[c]['AP50_95'] for c in range(4)])
    return {'AP50': dict(zip(NAMES, ap.tolist())), 'AP50_95': dict(zip(NAMES, ap95.tolist())), 'n_gt': dict(zip(NAMES, n.tolist())),
            'mAP50_4cls': float(np.nanmean(ap)), 'mAP50_3states': float(np.nanmean(ap[:3])),
            'mAP50_weighted': float(np.nansum(ap * n) / n.sum()), 'mAP50_95_4cls': float(np.nanmean(ap95))}


if __name__ == '__main__':
    tag, run, imgsz = sys.argv[1], sys.argv[2], int(sys.argv[3])
    split = sys.argv[4] if len(sys.argv) > 4 else 'test'
    files = sorted(q.replace(chr(92), "/") for q in glob.glob(f"{R}/data/bstld/{split}/images/*.png"))
    pr = predict_list(f"{R}/runs/{run}/weights/best.pt", files, imgsz, batch=8)
    pickle.dump(pr, open(f"{R}/results/bstld_{tag}_{split}.pkl", 'wb'))
    s = score(pr, files)
    json.dump(s, open(f"{R}/EffDet/results/bstld_{tag}_{split}.json", 'w'), indent=1)
    print(tag, split, 'frames', len(files), 'mAP50 4cls %.3f 3states %.3f weighted %.3f' % (s['mAP50_4cls'], s['mAP50_3states'], s['mAP50_weighted']),
          {k: round(v, 3) for k, v in s['AP50'].items()}, flush=True)
