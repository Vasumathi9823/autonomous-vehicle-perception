"""Score plain detector vs cascade on the held-out test fold(s) with ONE evaluator (ap_eval).
usage: python eval_cascade.py FOLD [FOLD ...]   (needs runs/base_y11n_f{t} and runs/stage2_f{t})
Writes results/v2cascade_f{t}.json and results/preds_v2cascade_f{t}.pkl, results/preds_v2base_f{t}.pkl"""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from ap_eval import evaluate
from predict_cache import predict_list, load_gts
import cascade as C
R = C.R
LEDC = [5, 6, 7]


def mean_led(res, k='AP50'):
    return float(np.mean([res[c][k] for c in LEDC]))


def run(t, betas=(0.0, 0.5, 1.0)):
    files = [l.strip() for l in open(f"{C.D}/splits/fold{t}_test.txt") if l.strip()]
    vfiles = [l.strip() for l in open(f"{C.D}/splits/fold{t}_val.txt") if l.strip()]
    gt, vgt = load_gts(files), load_gts(vfiles)
    s1 = f"{R}/runs/v2_base_f{t}/weights/best.pt"
    s2 = f"{R}/runs/s2v2_f{t}/weights/best.pt"
    base = predict_list(s1, files)
    pickle.dump(base, open(f"{R}/results/preds_v2base_f{t}.pkl", 'wb'))
    out = {'fold': t, 'baseline': evaluate(base, gt, LEDC)}
    # choose beta on the validation fold (never on test)
    best_b, best_v = None, -1
    for b in betas:
        _, vp = C.run_cascade(t, s1, s2, vfiles, beta=b)
        v = mean_led(evaluate(vp, vgt, LEDC))
        out[f'val_led_ap50_beta{b}'] = v
        if v > best_v:
            best_b, best_v = b, v
    _, cp = C.run_cascade(t, s1, s2, files, beta=best_b)
    pickle.dump(cp, open(f"{R}/results/preds_v2cascade_f{t}.pkl", 'wb'))
    out['beta'] = best_b
    out['cascade'] = evaluate(cp, gt, LEDC)
    out['baseline_led_ap50'] = mean_led(out['baseline']); out['cascade_led_ap50'] = mean_led(out['cascade'])
    json.dump(out, open(f"{R}/results/v2cascade_f{t}.json", 'w'), indent=1)
    print(t, 'beta', best_b, 'baseline LED AP50 %.3f -> cascade %.3f' % (out['baseline_led_ap50'], out['cascade_led_ap50']),
          {c: (round(out['baseline'][c]['AP50'], 3), round(out['cascade'][c]['AP50'], 3)) for c in LEDC}, flush=True)


if __name__ == '__main__':
    for t in map(int, sys.argv[1:]):
        run(t)
