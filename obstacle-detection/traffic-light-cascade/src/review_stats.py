"""Statistics for the review answers, CPU only, from saved predictions.

boot     block bootstrap of mean AP differences on the BSTLD test video. The video is one continuous drive, so frames are resampled in blocks
         of 150 consecutive frames (about 10 s at 15 frames per second) instead of single frames. 2,000 resamples, percentile intervals.
delay    first reading of lights that appear in the video. Annotated lights are linked across consecutive frames into tracks. For every track
         that starts after the first frame and lasts at least 10 frames, the delay is the number of frames from its first annotation to its
         first correct reading (correct state, confidence >= 0.25, IoU >= 0.5). Compared between a search on every frame (N1), fixed
         intervals (N5, N10) and the adaptive interval (A10, A30) of review_temporal.py.
usage: python review_stats.py boot | delay | all
"""
import sys, json, pickle, os
import numpy as np
from review_common import R, OUT, test_files, frame_records, map_from_records, load, read_flags, binned, iou_mat
from predict_cache import load_gts
sys.path.insert(0, R + "/EffDet/code")


def two_step(q):
    import bstld_cascade as BC
    cache = pickle.load(open(f"{R}/results/bstld_s2cache_s16_n{q}_test.pkl", 'rb'))
    return BC.assemble(cache, 20, 0.02, 0.5)[0]


def plain(tag):
    return pickle.load(open(f"{R}/results/bstld_{tag}_test.pkl", 'rb'))


def boot(files, gts, B=2000, block=150, seed=0):
    systems = {f"plain{q}": plain(f"n{q}") for q in (640, 960, 1280)}
    systems.update({f"two{q}": two_step(q) for q in (640, 960, 1280)})
    for q in (960, 1280):
        f = f"{OUT}/temporal_bstld_n{q}_N5.pkl"
        if os.path.exists(f):
            systems[f"two{q}_N5"] = load(f"temporal_bstld_n{q}_N5")['preds']
    for extra, tag in (('plain_s960', 's960'),):
        if os.path.exists(f"{R}/results/bstld_{tag}_test.pkl"):
            systems[extra] = plain(tag)
    if os.path.exists(f"{OUT}/sahi_n640.pkl"):
        systems['sahi640'] = load('sahi_n640')
    if os.path.exists(f"{OUT}/cascade_s960.pkl"):
        systems['two_s960'] = load('cascade_s960')
    rec = {k: frame_records(v, gts) for k, v in systems.items()}
    point = {k: map_from_records(r, files)[0] for k, r in rec.items()}
    pairs = [('two640', 'plain640'), ('two960', 'plain960'), ('two1280', 'plain1280'), ('two960', 'plain1280'), ('two1280', 'plain1280'),
             ('two960_N5', 'plain1280'), ('two1280_N5', 'plain1280'), ('two960_N5', 'two960'), ('plain_s960', 'two960'), ('sahi640', 'two640'),
             ('plain_s960', 'plain960'), ('two1280', 'plain_s960'), ('two1280', 'sahi640'), ('two_s960', 'plain_s960'), ('two_s960', 'two1280')]
    pairs = [p for p in pairs if p[0] in rec and p[1] in rec]
    nb = int(np.ceil(len(files) / block))
    blocks = [files[i * block:(i + 1) * block] for i in range(nb)]
    from ap_eval import compute_ap
    # per system, class and block: concatenated confidences, true positive flags and number of lights (fast resampling)
    pre = {}
    for k in set(x for p in pairs for x in p):
        pre[k] = {c: [(np.concatenate([rec[k][f][c][0] for f in bl]), np.concatenate([rec[k][f][c][1] for f in bl]).astype(float),
                       sum(rec[k][f][c][2] for f in bl)) for bl in blocks] for c in (0, 1, 2)}

    def fast_map(k, pick):
        aps = []
        for c in (0, 1, 2):
            f = np.concatenate([pre[k][c][j][0] for j in pick]); t = np.concatenate([pre[k][c][j][1] for j in pick])
            n = sum(pre[k][c][j][2] for j in pick)
            if n == 0:
                aps.append(np.nan); continue
            o = np.argsort(-f, kind='stable'); t = t[o]
            tpc, fpc = np.cumsum(t), np.cumsum(1 - t)
            aps.append(compute_ap(tpc / n, tpc / np.maximum(tpc + fpc, 1e-12))[0] if len(t) else 0.0)
        return aps

    # read fraction of small lamps per block: (number of lights, number read) for lamp diameter bins
    LB = [(3, 5), (5, 8), (8, 1000)]
    from review_matched import thr_at_precision
    thr = {k: thr_at_precision(rec[k], 0.9) for k in pre}          # every system at its own precision 0.9 operating point
    print('thresholds at precision 0.9', {k: round(v, 3) for k, v in thr.items()}, flush=True)
    rd = {}
    for k in pre:
        rows_b = []
        for bl in blocks:
            r = read_flags(systems[k], {f: gts[f] for f in bl}, conf=thr[k])
            rows_b.append([(int(((r[:, 0] >= a) & (r[:, 0] < b)).sum()), int(r[(r[:, 0] >= a) & (r[:, 0] < b), 2].sum())) if len(r) else (0, 0) for a, b in LB])
        rd[k] = np.array(rows_b, float)          # blocks x bins x 2

    def metrics(k, pick):
        ap = fast_map(k, pick)
        m = {'mAP3': float(np.nanmean(ap)), 'red': ap[0], 'green': ap[1], 'yellow': ap[2], 'mAP_red_green': float(np.nanmean(ap[:2]))}
        s = rd[k][pick].sum(0)
        for (a, b), (n, ok) in zip(LB, s):
            m[f"read_{a}_{b}px"] = ok / max(n, 1)
        return m

    allb = np.arange(nb)
    full = {k: metrics(k, allb) for k in pre}
    for k in pre:
        print(k, 'point %.4f' % point[k], 'fast %.4f' % full[k]['mAP3'], {a: round(v, 3) for a, v in full[k].items()}, flush=True)
    rng = np.random.default_rng(seed)
    diffs = {f"{a} - {b}": {m: [] for m in full[a]} for a, b in pairs}
    for _ in range(B):
        pick = rng.integers(0, nb, nb)
        m = {k: metrics(k, pick) for k in pre}
        for a, b in pairs:
            for name in full[a]:
                diffs[f"{a} - {b}"][name].append(m[a][name] - m[b][name])
    out = {'point': full, 'block_frames': block, 'resamples': B, 'differences': {}}
    for k, dv in diffs.items():
        a, b = k.split(' - ')
        out['differences'][k] = {}
        for name, v in dv.items():
            v = np.array(v, float)
            out['differences'][k][name] = {'point': full[a][name] - full[b][name], 'ci95': [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]}
        print(k, ' | '.join(f"{n} {d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]" for n, d in out['differences'][k].items()), flush=True)
    json.dump(out, open(f"{OUT}/bootstrap.json", 'w'), indent=1)


def tracks(files, gts, min_len=10):
    """link annotated lights (all four classes) across consecutive frames by IoU >= 0.1 or centre distance below the box length."""
    active, done = [], []
    for i, p in enumerate(files):
        g = gts[p]
        used, new_active = set(), []
        for tr in active:
            j_best, d_best = None, 1e9
            lx = tr['boxes'][-1]
            for j, x in enumerate(g):
                if j in used:
                    continue
                iou = iou_mat(lx[None, 1:], x[None, 1:])[0, 0]
                d = np.hypot((x[1] - lx[1]) * 1280, (x[2] - lx[2]) * 720)
                L = max(lx[3] * 1280, lx[4] * 720)
                if iou >= 0.1 or d < L:
                    if d < d_best:
                        j_best, d_best = j, d
            if j_best is not None:
                used.add(j_best)
                tr['boxes'].append(g[j_best]); tr['frames'].append(i)
                new_active.append(tr)
            else:
                done.append(tr)
        for j, x in enumerate(g):
            if j not in used:
                new_active.append({'start': i, 'boxes': [x], 'frames': [i]})
        active = new_active
    done += active
    return [t for t in done if t['start'] > 0 and len(t['frames']) >= min_len]


def first_read(tr, preds, files, conf=0.25):
    for k, (i, x) in enumerate(zip(tr['frames'], tr['boxes'])):
        c = int(x[0])
        if c == 3:
            continue
        pc, pf, pb = preds[files[i]]
        sel = np.where((pc == c) & (pf >= conf))[0]
        if len(sel) and iou_mat(x[None, 1:], pb[sel]).max() >= 0.5:
            return k
    return None


def delay(files, gts):
    """every system at its own precision 0.9 operating point (the same matching as the read fractions of the paper)."""
    from review_matched import thr_at_precision
    trs = tracks(files, gts)
    trs = [t for t in trs if any(int(x[0]) != 3 for x in t['boxes'])]
    res = {'tracks': len(trs), 'median_track_length': float(np.median([len(t['frames']) for t in trs])), 'precision': 0.9}
    for q in (960, 1280):
        base = None
        runs = [('plain', plain(f"n{q}"), None)]
        for mode in ('N1', 'N3', 'N5', 'N10', 'N30', 'A10', 'A30'):
            f = f"temporal_bstld_n{q}_{mode}"
            if os.path.exists(f"{OUT}/{f}.pkl"):
                d = load(f)
                runs.append((mode, d['preds'], d['keys']))
        for mode, preds, keys in runs:
            thr = thr_at_precision(frame_records(preds, gts), 0.9)
            fr = [first_read(t, preds, files, thr) for t in trs]
            if mode == 'N1':
                base = fr
            ok = np.array([x is not None for x in fr])
            dd = np.array([x for x in fr if x is not None], float)
            r = {'threshold': float(thr), 'read_fraction': float(ok.mean()), 'delay_median': float(np.median(dd)),
                 'delay_p90': float(np.percentile(dd, 90)), 'delay_mean': float(dd.mean()),
                 'key_fraction': float(keys.mean()) if keys is not None else 1.0}
            if base is not None and mode not in ('N1', 'plain'):
                both = [(a, b) for a, b in zip(fr, base) if a is not None and b is not None]
                extra = np.array([a - b for a, b in both], float)
                r.update({'extra_delay_mean': float(extra.mean()), 'extra_delay_median': float(np.median(extra)),
                          'extra_delay_p90': float(np.percentile(extra, 90)), 'extra_delay_max': float(extra.max()),
                          'frac_extra_delay_le_N': float(np.mean(extra <= int(mode[1:]) - 1)) if mode.startswith('N') else None,
                          'read_by_N1_not_by_mode': int(sum(1 for a, b in zip(fr, base) if a is None and b is not None)),
                          'read_by_mode_not_by_N1': int(sum(1 for a, b in zip(fr, base) if a is not None and b is None))})
            res[f"{q}_{mode}"] = r
            print(q, mode, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        # plain detector versus two step on every frame: how much earlier the two step scheme first reads a new light
        pl = [first_read(t, runs[0][1], files, res[f"{q}_plain"]['threshold']) for t in trs]
        if base is not None:
            both = [(a, b) for a, b in zip(pl, base) if a is not None and b is not None]
            e = np.array([a - b for a, b in both], float)
            res[f"{q}_plain_minus_N1"] = {'mean': float(e.mean()), 'median': float(np.median(e)), 'p90': float(np.percentile(e, 90)),
                                          'frac_two_earlier': float(np.mean(e > 0)), 'frac_plain_earlier': float(np.mean(e < 0)),
                                          'read_by_N1_only': int(sum(1 for a, b in zip(pl, base) if a is None and b is not None)),
                                          'read_by_plain_only': int(sum(1 for a, b in zip(pl, base) if a is not None and b is None))}
            print(q, 'plain - N1 frames', {k: round(v, 3) for k, v in res[f"{q}_plain_minus_N1"].items()}, flush=True)
    json.dump(res, open(f"{OUT}/delay.json", 'w'), indent=1)


if __name__ == '__main__':
    files = test_files()
    gts = load_gts(files)
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('delay', 'all'):
        delay(files, gts)
    if what in ('boot', 'all'):
        boot(files, gts)
