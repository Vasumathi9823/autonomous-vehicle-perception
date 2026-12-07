"""Label statistics on the original DEFT annotations (unique source frames only)."""
import os, json, re, collections
import numpy as np
R = r"<PROJECT_ROOT>\Revision_2026"
D = R + r"\data\deft_clean"
meta = json.load(open(D + r"\splits\fold_assignment.json"))['fold_of_file']
NAMES = ['3way', '4way', 'stop', 'pedx', 'car', 'red', 'green', 'yellow', 'slow', 'tlight']
W, H = 1920, 1080

def keyof(f):
    m = re.match(r'^(.+?)_(?:png|jpg)\.rf\.', f)
    return m.group(1) if m else f

seen = {}
for f in sorted(meta):
    seen.setdefault(keyof(f), f)           # one copy per source frame
imgs = list(seen.values())
print('unique source frames', len(imgs))

stats = collections.Counter()
sizes = collections.defaultdict(list)
inside_ratio = []
dups = 0
tl_per_led = collections.Counter()
frames_with = collections.Counter()
led_in_frame = collections.Counter()
for f in imgs:
    L = [tuple(map(float, l.split())) for l in open(f"{D}/labels/{f.rsplit('.', 1)[0]}.txt") if l.strip()]
    cls = [int(x[0]) for x in L]
    for c in set(cls):
        frames_with[NAMES[c]] += 1
    tl = [x for x in L if int(x[0]) == 9]
    leds = [x for x in L if int(x[0]) in (5, 6, 7)]
    for x in L:
        c = int(x[0]); stats[NAMES[c]] += 1
        sizes[NAMES[c]].append((x[3] * W, x[4] * H))
    for x in leds:
        inside = [t for t in tl if abs(x[1] - t[1]) <= t[3] / 2 and abs(x[2] - t[2]) <= t[4] / 2]
        stats['led_total'] += 1
        stats['led_inside_tlight'] += int(len(inside) > 0)
        stats['led_orphan'] += int(len(inside) == 0)
        if inside:
            t = inside[0]
            stats['led_rel_y_top'] += 0  # placeholder to keep keys stable
    for t in tl:
        n = sum(1 for x in leds if abs(x[1] - t[1]) <= t[3] / 2 and abs(x[2] - t[2]) <= t[4] / 2)
        tl_per_led[n] += 1
    # duplicates / same-box different class
    for i in range(len(L)):
        for j in range(i + 1, len(L)):
            a, b = L[i], L[j]
            if abs(a[1] - b[1]) < 1e-3 and abs(a[2] - b[2]) < 1e-3 and abs(a[3] - b[3]) < 2e-3 and abs(a[4] - b[4]) < 2e-3:
                dups += 1
    nled = len(leds)
    led_in_frame[nled] += 1

res = {'unique_frames': len(imgs),
       'instances': {k: stats[k] for k in NAMES},
       'frames_containing': dict(frames_with),
       'led_total': stats['led_total'], 'led_orphan': stats['led_orphan'],
       'led_orphan_pct': 100 * stats['led_orphan'] / max(1, stats['led_total']),
       'tlight_with_n_leds': dict(tl_per_led),
       'duplicate_pairs_same_box': dups,
       'size_px_1920x1080_median_wh': {k: list(np.median(np.array(v), 0).round(1)) for k, v in sizes.items()},
       'size_px_at_640_median_sqrt_area': {k: float(np.median(np.sqrt(np.array(v)[:, 0] * np.array(v)[:, 1]) * 640 / W).round(1)) for k, v in sizes.items()},
       }
print(json.dumps(res, indent=1))
json.dump(res, open(R + r"\results\label_stats_raw.json", 'w'), indent=1)
