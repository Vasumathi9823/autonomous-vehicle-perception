"""Contact sheet of audit flags (top-confidence examples of a given type) for visual verification.
usage: python audit_sheet.py TYPE PRED_CLASS GT_CLASS OUT [N]   (use '-' for empty)"""
import sys, csv, cv2, numpy as np
R = r"<PROJECT_ROOT>\Revision_2026"
typ, pc, gc, out = sys.argv[1:5]
N = int(sys.argv[5]) if len(sys.argv) > 5 else 12
pc = '' if pc == '-' else pc; gc = '' if gc == '-' else gc
rows = [r for r in csv.DictReader(open(R + r"\results\audit_flags.csv")) if r['type'] == typ and r['pred_class'] == pc and r['gt_class'] == gc]
rows.sort(key=lambda r: -float(r['conf']))
tiles = []
seen = set()
for r in rows:
    key = r['image'].split('.rf.')[0]
    if key in seen:
        continue
    seen.add(key)
    im = cv2.imread(r['image']); H, W = im.shape[:2]
    x, y, w, h = float(r['x']) * W, float(r['y']) * H, float(r['w']) * W, float(r['h']) * H
    s = int(max(w, h) * 3.5 + 40)
    x0, y0 = int(x - s / 2), int(y - s / 2)
    patch = np.full((s, s, 3), 114, np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + s, W), min(y0 + s, H)
    patch[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = im[sy0:sy1, sx0:sx1]
    # draw this flagged box (GT box for unsupported/confusion, predicted for missing)
    cv2.rectangle(patch, (int(x - x0 - w / 2), int(y - y0 - h / 2)), (int(x - x0 + w / 2), int(y - y0 + h / 2)), (0, 255, 255), 1)
    tiles.append(cv2.resize(patch, (200, 200)))
    cv2.putText(tiles[-1], f"{r['conf'][:4]}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    if len(tiles) >= N:
        break
while len(tiles) % 6:
    tiles.append(np.zeros((200, 200, 3), np.uint8))
cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]))
print(len(rows), 'flags of this type;', len(tiles), 'tiles')
