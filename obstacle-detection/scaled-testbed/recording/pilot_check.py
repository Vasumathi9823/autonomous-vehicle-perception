#!/usr/bin/env python3
"""Check a recorded testbed session on the PC before recording more (plan section 5, E0).

  python pilot_check.py data/pilot --lamp-mm 20
  python pilot_check.py data/pilot --lamp-mm 20 --roi 500,200,300,250     only look for the lamp inside x,y,w,h

For every clip folder (made by record.py) it reports:
  frames      saved vs expected, largest gap between saved frames (dropped or slow writing)
  exposure    range of exposure and gain the camera reported
  lamp        which colour is lit in each frame, lamp diameter in pixels (measured, and expected from fx and --lamp-mm),
              share of lamp pixels that are blown out (white core, colour lost)
  image       share of saturated pixels, focus (sharpness around the lamp), flicker (frame to frame brightness change)
              and banding (horizontal stripes that move between frames)
Writes <session>/pilot_report.md, pilot_report.csv and one contact sheet per clip in <session>/pilot_sheets/.
Needs only numpy and OpenCV.
"""
import argparse, csv, json, os, sys
import numpy as np
import cv2

STATES = ('red', 'yellow', 'green')
STATE_LETTER = {'red': 'R', 'yellow': 'Y', 'green': 'G', 'off': '-'}
DRAW = {'red': (0, 0, 255), 'yellow': (0, 220, 255), 'green': (0, 255, 0), 'off': (200, 200, 200)}

# Limits used for the flags. They are first guesses; the pilot is where they get checked.
MIN_SAVED_SHARE = 0.9       # saved / expected frames
MAX_GAP_FACTOR = 2.5        # largest gap / expected gap
MAX_BLOWN = 0.6             # share of lamp pixels with all channels >= 250
MAX_BANDING = 0.5           # % of mean brightness
MAX_FLICKER = 2.0           # % of mean brightness
MAX_IMAGE_SAT = 0.02        # share of image pixels with any channel >= 250


def hue_state(h):
    """OpenCV hue 0..179 -> red, yellow, green or None."""
    if h <= 10 or h >= 165:
        return 'red'
    if 14 <= h <= 38:
        return 'yellow'
    if 42 <= h <= 100:
        return 'green'
    return None


def find_lamp(img, roi=None):
    """Return the most lamp-like lit blob: dict(state, box, diameter, blown, pixels) or None.
    A lit lamp is bright (V >= 200) and has a clear colour (S >= 90) at least at its edge; its core may be white."""
    x0, y0 = 0, 0
    if roi:
        x0, y0, w, h = roi
        img = img[y0:y0 + h, x0:x0 + w]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hch, sch, vch = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    bright = (vch >= 200).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    best, best_score = None, 0.0
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < 2 or area > 40000:
            continue
        if max(w, h) > 4 * min(w, h) + 2:        # long thin blobs are tubes, reflections or edges
            continue
        pix = lab[y:y + h, x:x + w] == i
        # look at the blob and a 1 px ring around it for colour (a blown core has its colour only at the edge)
        ring = cv2.dilate(pix.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        ys, xs = np.nonzero(ring)
        ys, xs = ys + y, xs + x
        ok = (ys < img.shape[0]) & (xs < img.shape[1])
        ys, xs = ys[ok], xs[ok]
        col = sch[ys, xs] >= 90
        if col.sum() < max(2, 0.2 * len(ys)):
            continue
        hues = hch[ys, xs][col].astype(int)
        votes = {}
        for hv in hues:
            s = hue_state(hv)
            if s:
                votes[s] = votes.get(s, 0) + 1
        if not votes:
            continue
        state = max(votes, key=votes.get)
        purity = votes[state] / float(col.sum())
        if purity < 0.6:
            continue
        roundness = area / float(w * h)
        score = area * purity * min(1.0, roundness / 0.5) * (sch[ys, xs].mean() / 255.0)
        if score > best_score:
            sub = img[y:y + h, x:x + w][pix]
            blown = float((sub.min(axis=1) >= 250).mean())
            best_score = score
            best = {'state': state, 'box': (int(x + x0), int(y + y0), int(w), int(h)),
                    'diameter': float(2.0 * np.sqrt(area / np.pi)), 'width': int(max(w, h)),
                    'blown': blown, 'pixels': int(area)}
    return best


def row_banding(diff, mean_level):
    """Std of the high-pass row profile of a frame difference, in % of mean brightness."""
    r = np.median(diff, axis=1)          # median: a lamp switching on or off does not move it
    smooth = cv2.blur(r.reshape(-1, 1).astype(np.float32), (1, 41)).ravel()
    return float(np.std(r - smooth) / max(mean_level, 1.0) * 100.0)


def focus(gray, box=None, pad=40):
    if box:
        x, y, w, h = box
        gray = gray[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def read_frames(clip):
    with open(os.path.join(clip, 'frames.csv')) as f:
        return list(csv.DictReader(f))


def check_clip(clip, lamp_mm, roi, sheet_dir):
    meta = json.load(open(os.path.join(clip, 'meta.json')))
    rows = read_frames(clip)
    name = os.path.basename(clip)
    fps = meta.get('fps') or (3 if meta.get('mode') == 'static' else 10)
    secs = meta.get('seconds') or (14 if meta.get('mode') == 'static' else 20)
    expected = int(round(fps * secs))
    t = np.array([float(r['host_time_s']) for r in rows]) if rows else np.zeros(0)
    gap = float(np.diff(t).max()) if len(t) > 1 else 0.0
    expo = [float(r['exposure']) for r in rows if r['exposure'] not in ('', None)]
    gain = [float(r['gain']) for r in rows if r['gain'] not in ('', None)]

    imgs = [cv2.imread(os.path.join(clip, r['file'])) for r in rows]
    imgs = [im for im in imgs if im is not None]
    res = {'clip': name, 'mode': meta.get('mode'), 'dist': meta.get('dist'), 'light': meta.get('light'),
           'exposure_mode': meta.get('exposure_mode'), 'saved': len(rows), 'expected': expected,
           'read': len(imgs), 'max_gap_s': round(gap, 3),
           'exposure': '%g-%g' % (min(expo), max(expo)) if expo else '',
           'gain': '%g-%g' % (min(gain), max(gain)) if gain else ''}
    if not imgs:
        res['flags'] = 'no images'
        return res

    grays = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) for im in imgs]
    med = np.median(np.stack(grays), axis=0)
    level = float(med.mean())
    lamps = [find_lamp(im, roi) for im in imgs]
    seq = ''.join(STATE_LETTER[l['state']] if l else '-' for l in lamps)
    counts = {s: sum(1 for l in lamps if l and l['state'] == s) for s in STATES}
    counts['off'] = sum(1 for l in lamps if not l)
    diam = [l['diameter'] for l in lamps if l]
    width = [l['width'] for l in lamps if l]
    blown = [l['blown'] for l in lamps if l]
    best = max((l for l in lamps if l), key=lambda l: l['pixels'], default=None)
    fx = meta.get('fx')
    exp_px = fx * lamp_mm / 1000.0 / float(meta['dist']) if (fx and lamp_mm and meta.get('dist')) else None

    res.update({
        'states': ' '.join('%s=%d' % (s, counts[s]) for s in STATES + ('off',)),
        'sequence': seq,
        'lamp_diam_px': round(float(np.median(diam)), 1) if diam else '',
        'lamp_width_px': int(np.median(width)) if width else '',
        'expected_px': round(exp_px, 1) if exp_px else '',
        'lamp_blown': round(float(np.median(blown)), 2) if blown else '',
        'image_sat': round(float(np.mean([(im.max(axis=2) >= 250).mean() for im in imgs])), 4),
        'focus_lamp': round(float(np.median([focus(g, best['box'] if best else None) for g in grays])), 1),
        'flicker_pct': round(float(np.std([g.mean() for g in grays]) / max(level, 1) * 100), 2),
        'banding_pct': round(float(np.median([row_banding(g - med, level) for g in grays])), 3),
        'lamp_box': '%d,%d,%d,%d' % best['box'] if best else '',
    })

    flags = []
    if len(rows) < MIN_SAVED_SHARE * expected:
        flags.append('only %d of %d frames saved' % (len(rows), expected))
    if gap > MAX_GAP_FACTOR / float(fps):
        flags.append('gap of %.2f s between frames' % gap)
    if not diam:
        flags.append('no lit lamp found (use --roi, or check exposure)')
    else:
        if meta.get('mode') == 'static' and min(counts[s] for s in STATES) == 0:
            flags.append('not all three states seen while cycling')
        if blown and np.median(blown) > MAX_BLOWN:
            flags.append('lamp core blown out')
        if exp_px and diam and not (0.5 * exp_px <= np.median(diam) <= 2.5 * exp_px):
            flags.append('lamp size far from expected (check distance, lamp mm, or glow)')
        lens = set(width)
        if len(lens) > 1 and (max(width) - min(width)) > max(3, 0.5 * np.median(width)):
            flags.append('lamp width varies a lot between frames')
    if res['banding_pct'] > MAX_BANDING:
        flags.append('moving bands (tube flicker)')
    if res['flicker_pct'] > MAX_FLICKER:
        flags.append('brightness changes between frames')
    if res['image_sat'] > MAX_IMAGE_SAT:
        flags.append('%.1f%% of image saturated' % (100 * res['image_sat']))
    res['flags'] = '; '.join(flags) if flags else 'ok'

    if sheet_dir:
        make_sheet(imgs, lamps, best, res, os.path.join(sheet_dir, name + '.png'))
    return res


def make_sheet(imgs, lamps, best, res, path, zoom_px=40, zoom=4):
    """Full frame with the lamp box, then one zoomed crop around the lamp for each state seen."""
    full = imgs[len(imgs) // 2].copy()
    for im, l in zip(imgs, lamps):
        if l:
            x, y, w, h = l['box']
            cv2.rectangle(full, (x - 2, y - 2), (x + w + 2, y + h + 2), DRAW[l['state']], 1)
    tiles = []
    if best:
        cx = best['box'][0] + best['box'][2] // 2
        cy = best['box'][1] + best['box'][3] // 2
        for s in STATES + ('off',):
            idx = [i for i, l in enumerate(lamps) if (l['state'] if l else 'off') == s]
            if not idx:
                continue
            im = imgs[idx[len(idx) // 2]]
            x0 = int(np.clip(cx - zoom_px, 0, im.shape[1] - 2 * zoom_px))
            y0 = int(np.clip(cy - zoom_px, 0, im.shape[0] - 2 * zoom_px))
            crop = cv2.resize(im[y0:y0 + 2 * zoom_px, x0:x0 + 2 * zoom_px], None, fx=zoom, fy=zoom,
                              interpolation=cv2.INTER_NEAREST)
            cv2.putText(crop, s, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, DRAW[s], 2)
            tiles.append(crop)
    if tiles:
        strip = np.hstack(tiles)
        scale = full.shape[1] / float(strip.shape[1])
        if scale < 1:
            strip = cv2.resize(strip, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        pad = np.zeros((strip.shape[0], full.shape[1] - strip.shape[1], 3), np.uint8)
        full = np.vstack([full, np.hstack([strip, pad])])
    head = np.zeros((30, full.shape[1], 3), np.uint8)
    cv2.putText(head, '%s  lamp %s px  %s' % (res['clip'], res.get('lamp_diam_px'), res['flags'])[:150], (6, 21),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
    cv2.imwrite(path, np.vstack([head, full]))


COLS = ['clip', 'dist', 'light', 'exposure_mode', 'saved', 'expected', 'max_gap_s', 'exposure', 'gain', 'states',
        'lamp_diam_px', 'lamp_width_px', 'expected_px', 'lamp_blown', 'image_sat', 'focus_lamp', 'flicker_pct',
        'banding_pct', 'lamp_box', 'flags']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('session', help='folder with the clip folders, e.g. data/pilot')
    ap.add_argument('--lamp-mm', type=float, help='lamp diameter in mm, for the expected size in pixels')
    ap.add_argument('--roi', help='x,y,w,h in the 1280 x 720 image where the light is')
    ap.add_argument('--no-sheets', action='store_true')
    a = ap.parse_args()
    roi = tuple(int(v) for v in a.roi.split(',')) if a.roi else None
    clips = sorted(os.path.join(a.session, d) for d in os.listdir(a.session)
                   if os.path.isfile(os.path.join(a.session, d, 'frames.csv')))
    if not clips:
        sys.exit('no clip folders with frames.csv in %s' % a.session)
    sheet_dir = None if a.no_sheets else os.path.join(a.session, 'pilot_sheets')
    if sheet_dir and not os.path.isdir(sheet_dir):
        os.makedirs(sheet_dir)
    results = []
    for c in clips:
        r = check_clip(c, a.lamp_mm, roi, sheet_dir)
        results.append(r)
        print('%-40s %s' % (r['clip'], r['flags']))

    with open(os.path.join(a.session, 'pilot_report.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, COLS + ['sequence'], extrasaction='ignore')
        w.writeheader()
        w.writerows(results)
    short = ['clip', 'saved', 'expected', 'exposure', 'gain', 'states', 'lamp_diam_px', 'expected_px', 'lamp_blown',
             'focus_lamp', 'flicker_pct', 'banding_pct', 'flags']
    with open(os.path.join(a.session, 'pilot_report.md'), 'w') as f:
        f.write('# Pilot check: %s\n\n' % os.path.basename(os.path.abspath(a.session)))
        f.write('Lamp diameter given: %s mm. Search area: %s.\n\n' % (a.lamp_mm or 'not given', a.roi or 'whole image'))
        f.write('| ' + ' | '.join(short) + ' |\n|' + '---|' * len(short) + '\n')
        for r in results:
            f.write('| ' + ' | '.join(str(r.get(k, '')) for k in short) + ' |\n')
        f.write('\nLamp state per frame (R, Y, G, - for none):\n\n')
        for r in results:
            f.write('- `%s` %s\n' % (r['clip'], r.get('sequence', '')))
    print('report: %s' % os.path.join(a.session, 'pilot_report.md'))


if __name__ == '__main__':
    main()
