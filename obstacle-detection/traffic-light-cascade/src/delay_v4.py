"""Delay of the first recognition of lights that enter the view (review_stats.delay), with thresholds selected on the validation drives.

Version 3 re-estimated the threshold at precision 0.9 on the test video for every mode. Here the thresholds are fixed beforehand:
  plain    YOLO11n of width q, run 0: its validation threshold (precision 0.9 on the validation drives);
  N1..N30  the cascade of width q, run 0: the validation threshold of the cascade with N = 1 (keyframe every frame), applied unchanged
           to every keyframe interval. BSTLD has no continuous validation video, so a threshold for N > 1 cannot be selected on
           validation data. Between keyframes the proposal score is the fused score of the previous frame, so the scores of N > 1 are
           calibrated differently, and the precision that this threshold gives on the test video is reported for every mode.
Tracks, first correct recognition (correct state, score >= threshold, IoU >= 0.5) and all other definitions as in review_stats.py.
usage: python delay_v4.py -> EffDet/results/next/delay_v4.json
"""
import glob, json, pickle, os
import numpy as np
from review_common import R, OUT as ROUT, test_files, frame_records, load
from review_matched import thr_at_precision
from review_stats import tracks, first_read
from predict_cache import load_gts
import bstld_cascade as BC
from d80_ci import OUT


def pooled_precision(preds, gts, thr):
    rec = frame_records(preds, gts)
    f = np.concatenate([rec[p][c][0] for p in rec for c in (0, 1, 2)]); t = np.concatenate([rec[p][c][1] for p in rec for c in (0, 1, 2)])
    return float(t[f >= thr].mean())


files = test_files(); gts = load_gts(files)
vfiles = sorted(q.replace(chr(92), "/") for q in glob.glob(f"{R}/data/bstld/val/images/*.png")); vgts = load_gts(vfiles)
trs = [t for t in tracks(files, gts) if any(int(x[0]) != 3 for x in t['boxes'])]
res = {'tracks': len(trs), 'median_track_length': float(np.median([len(t['frames']) for t in trs]))}
for q in (960, 1280):
    beta = float(json.load(open(f"{R}/EffDet/results/bstld_cascade_s16_n{q}.json"))['beta'])
    thr_plain = thr_at_precision(frame_records(pickle.load(open(f"{R}/results/bstld_n{q}_val.pkl", 'rb')), vgts), 0.9)
    thr_casc = thr_at_precision(frame_records(BC.assemble(pickle.load(open(f"{R}/results/bstld_s2cache_s16_n{q}_val.pkl", 'rb')), 20, 0.02, beta)[0], vgts), 0.9)
    runs = [('plain', pickle.load(open(f"{R}/results/bstld_n{q}_test.pkl", 'rb')), None, thr_plain)]
    for mode in ('N1', 'N3', 'N5', 'N10', 'N30'):
        f = f"temporal_bstld_n{q}_{mode}"
        if os.path.exists(f"{ROUT}/{f}.pkl"):
            d = load(f); runs.append((mode, d['preds'], d['keys'], thr_casc))
    base = None
    for mode, preds, keys, thr in runs:
        fr = [first_read(t, preds, files, thr) for t in trs]
        if mode == 'N1':
            base = fr
        ok = np.array([x is not None for x in fr]); dd = np.array([x for x in fr if x is not None], float)
        r = {'threshold_from_validation': float(thr), 'test_precision': pooled_precision(preds, gts, thr), 'read_fraction': float(ok.mean()),
             'never_recognized': int((~ok).sum()), 'delay_median': float(np.median(dd)), 'delay_p90': float(np.percentile(dd, 90))}
        if base is not None and mode not in ('N1', 'plain'):
            both = [(a, b) for a, b in zip(fr, base) if a is not None and b is not None]
            extra = np.array([a - b for a, b in both], float)
            r.update({'extra_delay_median': float(np.median(extra)), 'extra_delay_p90': float(np.percentile(extra, 90)),
                      'frac_extra_delay_le_N_minus_1': float(np.mean(extra <= int(mode[1:]) - 1)),
                      'read_by_N1_not_by_mode': int(sum(1 for a, b in zip(fr, base) if a is None and b is not None))})
        res[f"{q}_{mode}"] = r
        print(q, mode, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    pl = [first_read(t, runs[0][1], files, thr_plain) for t in trs]
    both = [(a, b) for a, b in zip(pl, base) if a is not None and b is not None]
    e = np.array([a - b for a, b in both], float)
    res[f"{q}_plain_minus_N1"] = {'frac_cascade_earlier': float(np.mean(e > 0)), 'frac_plain_earlier': float(np.mean(e < 0)),
                                  'n_pairs': len(both), 'read_by_N1_only': int(sum(1 for a, b in zip(pl, base) if a is None and b is not None)),
                                  'read_by_plain_only': int(sum(1 for a, b in zip(pl, base) if a is not None and b is None))}
    print(q, 'plain vs N1', res[f"{q}_plain_minus_N1"], flush=True)
json.dump(res, open(f"{OUT}/delay_v4.json", 'w'), indent=1)
