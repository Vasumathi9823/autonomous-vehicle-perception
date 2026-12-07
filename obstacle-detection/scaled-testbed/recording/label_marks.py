#!/usr/bin/env python3
"""Label the static grid cheaply (plan section 5, E1): one labelled image per floor mark, copied to all its clips.

The car does not move within a mark, so the traffic light head and its three lamps are at the same pixels in every
clip of that mark (all lighting codes, auto and fixed exposure). The state of each frame is read from which lamp
position is bright.

  python label_marks.py label data/P4_test            draw boxes once per mark (opens a window), saves marks.json
  python label_marks.py label data/P4_test --dist 7   only that mark (also to redo it)
  python label_marks.py apply data/P4_test            writes labels.csv in every static clip + labels_summary.csv

Drawing: drag a box, then Enter or Space to accept, c to skip (for a lamp the light does not have).
  1. the whole head (housing) on the full image
  2. red, yellow and green lamp on an enlarged view of the head
marks.json is plain text and can also be edited by hand. Boxes are x, y, w, h in the 1280 x 720 image.
Needs only numpy and OpenCV (the label step needs a screen).
"""
import argparse, csv, glob, json, os, sys
import numpy as np
import cv2

LAMPS = ('red', 'yellow', 'green')


def static_clips(session):
    out = []
    for d in sorted(glob.glob(os.path.join(session, 'static_*'))):
        if os.path.isfile(os.path.join(d, 'meta.json')) and os.path.isfile(os.path.join(d, 'frames.csv')):
            out.append((d, json.load(open(os.path.join(d, 'meta.json')))))
    return out


def dist_key(d):
    return '%g' % float(d)


def frames(clip):
    with open(os.path.join(clip, 'frames.csv')) as f:
        return [r['file'] for r in csv.DictReader(f)]


def load_marks(session):
    p = os.path.join(session, 'marks.json')
    return json.load(open(p)) if os.path.isfile(p) else {}


def save_marks(session, marks):
    with open(os.path.join(session, 'marks.json'), 'w') as f:
        json.dump(marks, f, indent=1, sort_keys=True)


def pick_image(clips):
    """A well lit frame of the mark: prefer lighting 'all', automatic exposure, middle frame."""
    def rank(c):
        m = c[1]
        return (m.get('light') != 'all', m.get('exposure_mode') != 'auto')
    clip = sorted(clips, key=rank)[0][0]
    names = frames(clip)
    return os.path.join(clip, names[len(names) // 2])


def zoom_view(img, head, pad=0.6, target=640):
    """Crop around the head with a margin and enlarge it. Returns view, x0, y0, scale."""
    x, y, w, h = head
    px, py = int(w * pad) + 4, int(h * pad) + 4
    x0, y0 = max(0, x - px), max(0, y - py)
    x1, y1 = min(img.shape[1], x + w + px), min(img.shape[0], y + h + py)
    crop = img[y0:y1, x0:x1]
    scale = max(1, int(target / float(max(crop.shape[:2]))))
    return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST), x0, y0, scale


def from_view(box, x0, y0, scale):
    """Box drawn on the enlarged view -> box in the full image (rounded outward)."""
    x, y, w, h = box
    fx0, fy0 = x0 + x / float(scale), y0 + y / float(scale)
    fx1, fy1 = x0 + (x + w) / float(scale), y0 + (y + h) / float(scale)
    ix0, iy0 = int(np.floor(fx0)), int(np.floor(fy0))
    return [ix0, iy0, int(np.ceil(fx1)) - ix0, int(np.ceil(fy1)) - iy0]


def select(title, img):
    box = cv2.selectROI(title, img, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(title)
    return [int(v) for v in box] if box[2] > 0 and box[3] > 0 else None


def cmd_label(session, only):
    clips = static_clips(session)
    if not clips:
        sys.exit('no static clips in %s' % session)
    by_dist = {}
    for c in clips:
        by_dist.setdefault(dist_key(c[1]['dist']), []).append(c)
    marks = load_marks(session)
    for d in sorted(by_dist, key=float, reverse=True):
        if only is not None and d != dist_key(only):
            continue
        if d in marks and only is None:
            print('mark %s m already labelled (use --dist %s to redo)' % (d, d))
            continue
        path = pick_image(by_dist[d])
        img = cv2.imread(path)
        print('mark %s m: %s' % (d, path))
        head = select('%s m: box around the whole head, Enter' % d, img)
        if not head:
            print('  skipped')
            continue
        view, x0, y0, scale = zoom_view(img, head)
        lamps = {}
        for s in LAMPS:
            b = select('%s m: %s lamp, Enter (c = no such lamp)' % (d, s), view)
            lamps[s] = from_view(b, x0, y0, scale) if b else None
        marks[d] = {'image': os.path.relpath(path, session).replace('\\', '/'), 'head': head, 'lamps': lamps}
        save_marks(session, marks)
        print('  saved', marks[d])


def lamp_score(hsv, box, grow=1):
    """Brightness of a lamp position: mean V of its brightest quarter of pixels (works for 2 px lamps too)."""
    x, y, w, h = box
    x0, y0 = max(0, x - grow), max(0, y - grow)
    v = hsv[y0:y + h + grow, x0:x + w + grow, 2].ravel().astype(np.float32)
    if v.size == 0:
        return 0.0
    k = max(1, v.size // 4)
    return float(np.sort(v)[-k:].mean())


def cmd_apply(session, threshold):
    marks = load_marks(session)
    if not marks:
        sys.exit('no marks.json in %s: run the label step first' % session)
    summary = []
    for clip, meta in static_clips(session):
        mk = marks.get(dist_key(meta['dist']))
        name = os.path.basename(clip)
        if not mk:
            print('%-40s no label for %s m, skipped' % (name, dist_key(meta['dist'])))
            continue
        lamps = [(s, b) for s, b in sorted(mk['lamps'].items()) if b]
        names = frames(clip)
        scores = []
        for n in names:
            img = cv2.imread(os.path.join(clip, n))
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if img is not None else None
            scores.append([lamp_score(hsv, b) if hsv is not None else np.nan for _, b in lamps])
        scores = np.array(scores, np.float32)
        off_level = np.nanpercentile(scores, 10, axis=0)       # each lamp is off most of the cycle
        rise = scores - off_level
        rows, counts, ambiguous = [], {s: 0 for s in LAMPS + ('off', 'unreadable')}, 0
        for i, n in enumerate(names):
            if np.isnan(rise[i]).any():
                state, margin = 'unreadable', ''
            else:
                on = [j for j in range(len(lamps)) if rise[i, j] > threshold]
                if not on:
                    state = 'off'
                else:
                    j = int(np.argmax(rise[i]))
                    state = lamps[j][0]
                    if len(on) > 1:
                        ambiguous += 1
                order = np.sort(rise[i])[::-1]
                margin = '%.0f' % (order[0] - (order[1] if len(order) > 1 else 0))
            counts[state] += 1
            box = dict(lamps).get(state)
            rows.append([n, state] + mk['head'] + (box if box else ['', '', '', '']) + [margin] +
                        ['%.0f' % v for v in scores[i]])
        with open(os.path.join(clip, 'labels.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['file', 'state', 'head_x', 'head_y', 'head_w', 'head_h', 'lamp_x', 'lamp_y', 'lamp_w', 'lamp_h',
                        'margin'] + ['v_%s' % s for s, _ in lamps])
            w.writerows(rows)
        seq = [r[1] for r in rows]
        bad_steps = sum(1 for a, b in zip(seq, seq[1:]) if a != b and (a, b) not in
                        {('red', 'yellow'), ('yellow', 'green'), ('green', 'off'), ('off', 'red')})
        note = []
        if ambiguous:
            note.append('%d frames with two lamps bright' % ambiguous)
        if bad_steps:
            note.append('%d state changes out of cycle order' % bad_steps)
        if meta.get('light') != 'day' and min(counts[s] for s in LAMPS) == 0:
            note.append('a state never seen')
        summary.append([name, dist_key(meta['dist']), meta.get('light'), meta.get('exposure_mode'), len(names)] +
                       [counts[s] for s in LAMPS + ('off', 'unreadable')] + ['; '.join(note) or 'ok'])
        print('%-40s %s' % (name, summary[-1][-1]))
    with open(os.path.join(session, 'labels_summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['clip', 'dist', 'light', 'exposure_mode', 'frames', 'red', 'yellow', 'green', 'off', 'unreadable',
                    'check'])
        w.writerows(summary)
    print('summary: %s' % os.path.join(session, 'labels_summary.csv'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['label', 'apply'])
    ap.add_argument('session')
    ap.add_argument('--dist', type=float, help='label only this mark (metres)')
    ap.add_argument('--threshold', type=float, default=40, help='V rise over the off level that counts as lit')
    a = ap.parse_args()
    if a.step == 'label':
        cmd_label(a.session, a.dist)
    else:
        cmd_apply(a.session, a.threshold)


if __name__ == '__main__':
    main()
