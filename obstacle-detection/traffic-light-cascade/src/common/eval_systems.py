"""Cache full-frame test predictions of every compared system with ONE inference code path (predict_cache) on the corrected
DEFT-v2 folds, so that all systems are scored by the same evaluator (ap_eval) in pooled_eval.py.

Systems:  p2, bddinit, res960   (plain detectors; the baseline preds_v2base_f*.pkl and preds_v2cascade_f*.pkl exist already)
          bddcascade            (stage 1 = BDD-pretrained detector, stage 2 = the same fold's refinement detector)
usage: python eval_systems.py SYS [SYS ...]
"""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from predict_cache import predict_list, load_gts
from ap_eval import evaluate
import cascade as C

R = C.R
LEDC = [5, 6, 7]
PLAIN = {'p2': ('v2_p2', 640), 'bddinit': ('v2_bddinit', 640), 'res960': ('v2_res960', 960), 'base': ('v2_base', 640)}


def mean_led(res):
    return float(np.mean([res[c]['AP50'] for c in LEDC]))


def plain(sys_name):
    prefix, sz = PLAIN[sys_name]
    for t in range(5):
        out = f"{R}/results/preds_v2{sys_name}_f{t}.pkl"
        if os.path.exists(out):
            continue
        files = [l.strip() for l in open(f"{C.D}/splits/fold{t}_test.txt") if l.strip()]
        pr = predict_list(f"{R}/runs/{prefix}_f{t}/weights/best.pt", files, sz)
        pickle.dump(pr, open(out, 'wb'))
        gt = load_gts(files)
        print(sys_name, t, 'LED AP50 %.3f' % mean_led(evaluate(pr, gt, LEDC)), flush=True)


def bddcascade():
    for t in range(5):
        out = f"{R}/results/preds_v2bddcascade_f{t}.pkl"
        if os.path.exists(out):
            continue
        files = [l.strip() for l in open(f"{C.D}/splits/fold{t}_test.txt") if l.strip()]
        vfiles = [l.strip() for l in open(f"{C.D}/splits/fold{t}_val.txt") if l.strip()]
        gt, vgt = load_gts(files), load_gts(vfiles)
        s1 = f"{R}/runs/v2_bddinit_f{t}/weights/best.pt"
        s2 = f"{R}/runs/s2v2_f{t}/weights/best.pt"
        best_b, best_v = None, -1
        for b in (0.0, 0.5, 1.0):                      # beta chosen on the validation fold only
            _, vp = C.run_cascade(t, s1, s2, vfiles, beta=b)
            v = mean_led(evaluate(vp, vgt, LEDC))
            if v > best_v:
                best_b, best_v = b, v
        _, cp = C.run_cascade(t, s1, s2, files, beta=best_b)
        pickle.dump(cp, open(out, 'wb'))
        json.dump({'beta': best_b, 'val_led_ap50': best_v, 'test_led_ap50': mean_led(evaluate(cp, gt, LEDC))},
                  open(f"{R}/results/v2bddcascade_f{t}.json", 'w'))
        print('bddcascade', t, 'beta', best_b, 'test LED AP50 %.3f' % mean_led(evaluate(cp, gt, LEDC)), flush=True)


if __name__ == '__main__':
    for s in sys.argv[1:]:
        bddcascade() if s == 'bddcascade' else plain(s)
