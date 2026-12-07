"""Contact sheet of orphan LED annotations (LED box centre not inside any traffic-light housing box)."""
import os, re, json, sys, random, collections
import numpy as np, cv2
R = r"<PROJECT_ROOT>\Revision_2026"
D = R + r"\data\deft_clean"
cls = int(sys.argv[1]); out = sys.argv[2]; N = int(sys.argv[3])
fo = json.load(open(D + r"\splits\fold_assignment.json"))['fold_of_file']
seen = {}
for f in sorted(fo):
    seen.setdefault(re.sub(r'\.rf\..*$', '', f), f)
random.seed(0)
items = []
for f in seen.values():
    L = [list(map(float, l.split())) for l in open(f"{D}/labels/{f.rsplit('.', 1)[0]}.txt") if l.strip()]
    par = [x for x in L if int(x[0]) == 9]
    for x in L:
        if int(x[0]) == cls and not any(abs(x[1] - p[1]) <= p[3] / 2 and abs(x[2] - p[2]) <= p[4] / 2 for p in par):
            items.append((f, x))
print('orphans of class', cls, len(items))
random.shuffle(items)
tiles = []
for f, x in items[:N]:
    im = cv2.imread(f"{D}/images/{f}"); H, W = im.shape[:2]
    cx, cy, w, h = x[1] * W, x[2] * H, x[3] * W, x[4] * H
    s = int(max(w, h) * 3 + 60)
    x0, y0 = int(cx - s / 2), int(cy - s / 2)
    patch = np.full((s, s, 3), 114, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = im[sy0:sy1, sx0:sx1]
    cv2.rectangle(patch, (int(cx - x0 - w / 2), int(cy - y0 - h / 2)), (int(cx - x0 + w / 2), int(cy - y0 + h / 2)), (0, 255, 255), 1)
    tiles.append(cv2.resize(patch, (200, 200)))
while len(tiles) % 6:
    tiles.append(np.zeros((200, 200, 3), np.uint8))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
