"""Ablation results at the matched operating point (pooled precision 0.9 over the three states), from the saved predictions of
review_ablation.py.  Also reports the mean AP over the three states and per class.  CPU only.
usage: python review_ablation_matched.py
"""
import glob, json, os
import numpy as np
from review_common import OUT, test_files, frame_records, read_flags, binned, load
from predict_cache import load_gts
from review_matched import thr_at_precision
from bstld_predict import score

if __name__ == '__main__':
    files = test_files()
    gts = load_gts(files)
    res = {}
    for f in sorted(glob.glob(f"{OUT}/ablation_*_*.pkl")):
        name = os.path.basename(f)[len('ablation_'):-4]
        pr = load(f"ablation_{name}")
        s = score(pr, files)
        t = thr_at_precision(frame_records(pr, gts), 0.9)
        rows = read_flags(pr, gts, conf=t)
        res[name] = {'mAP50_3states': s['mAP50_3states'], 'AP50': s['AP50'], 'mAP50_95_4cls': s['mAP50_95_4cls'], 'threshold': t,
                     'read_all': float(rows[:, 2].mean()), 'by_lamp': binned(rows, 0)}
        print(f"{name:28s} mAP3 {s['mAP50_3states']:.3f} thr {t:.3f} read {rows[:, 2].mean():.3f} |",
              ' '.join(f"{b['bin']}:{b['read']:.2f}" for b in res[name]['by_lamp'] if b['read'] is not None), flush=True)
    json.dump(res, open(f"{OUT}/ablation_matched.json", 'w'), indent=1)
