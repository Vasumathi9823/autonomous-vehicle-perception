"""Frame-level decision errors implied by the detector output, with Wilson 95% intervals.
Frame state = class of the highest-confidence LED detection above tau ('none' otherwise).
Safety-relevant errors: false-go (GT red, predicted green or none) and false-stop (GT green, predicted red/yellow/none).
usage: python decision_analysis.py TAG [TAG ...]"""
import os, sys, pickle, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from predict_cache import load_gts
from scipy.stats import beta
R = r"<PROJECT_ROOT>\Revision_2026"
NAMES = {5: 'red', 6: 'green', 7: 'yellow', -1: 'none'}


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, c - h, c + h)


def frame_states(tag):
    out = []
    for t in range(5):
        f = f"{R}/results/preds_{tag}_f{t}.pkl"
        if not os.path.exists(f):
            continue
        preds = pickle.load(open(f, 'rb'))
        gts = load_gts(list(preds))
        for p, g in gts.items():
            cl = sorted({int(c) for c in g[:, 0] if int(c) in (5, 6, 7)})
            pc, pf, pb = preds[p]
            m = np.isin(pc, (5, 6, 7))
            out.append((cl, pc[m], pf[m]))
    return out


def analyse(tag, taus=(0.1, 0.25, 0.35, 0.5)):
    fs = frame_states(tag)
    res = {}
    single = [(cl[0], pc, pf) for cl, pc, pf in fs if len(cl) == 1]
    nolight = [(pc, pf) for cl, pc, pf in fs if len(cl) == 0]
    for tau in taus:
        def pred(pc, pf):
            k = pf >= tau
            return int(pc[k][np.argmax(pf[k])]) if k.any() else -1
        r = {}
        reds = [pred(pc, pf) for c, pc, pf in single if c == 5]
        greens = [pred(pc, pf) for c, pc, pf in single if c == 6]
        yellows = [pred(pc, pf) for c, pc, pf in single if c == 7]
        r['n_red_frames'] = len(reds); r['n_green_frames'] = len(greens); r['n_yellow_frames'] = len(yellows)
        r['false_go'] = wilson(sum(1 for x in reds if x in (6, -1)), len(reds))
        r['red_missed'] = wilson(sum(1 for x in reds if x == -1), len(reds))
        r['red_correct'] = wilson(sum(1 for x in reds if x == 5), len(reds))
        r['false_stop_green'] = wilson(sum(1 for x in greens if x in (5, 7, -1)), len(greens))
        r['green_correct'] = wilson(sum(1 for x in greens if x == 6), len(greens))
        r['yellow_correct'] = wilson(sum(1 for x in yellows if x == 7), len(yellows))
        r['spurious_red_on_no_light'] = wilson(sum(1 for pc, pf in nolight if pred(pc, pf) == 5), len(nolight))
        res[str(tau)] = r
    return res


if __name__ == '__main__':
    allres = {}
    for tag in sys.argv[1:]:
        allres[tag] = analyse(tag)
        for tau, r in allres[tag].items():
            f = lambda w: f"{r[w][0]:.3f} [{r[w][1]:.3f},{r[w][2]:.3f}]"
            print(f"{tag:10s} tau={tau:5s} red n={r['n_red_frames']:3d} false-go {f('false_go')} | green n={r['n_green_frames']:3d} false-stop {f('false_stop_green')} | red-correct {f('red_correct')}")
    outn = 'decision_analysis_v2.json' if all(t.startswith('v2') for t in sys.argv[1:]) else 'decision_analysis.json'
    json.dump(allres, open(f"{R}/results/{outn}", 'w'), indent=1)
