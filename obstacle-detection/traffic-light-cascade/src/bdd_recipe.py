"""BDD100K with exactly the BSTLD protocol of the paper.

Differences found on 28 Nov between the BDD100K runs and the BSTLD protocol (the paper says the settings were transferred):
  - the BDD100K cascade used K = 40 proposals (cascade_bdd.run_cascade_bdd default), BSTLD and the paper use K = 20;
  - the BDD100K second stage crops had 2 copies per light and 1 background crop per training image (cascade_bdd.build(reps=2)),
    BSTLD has 4 copies per light and 2 background crops per training image (bstld_cascade.build, reps=4).
This script rebuilds the second stage crops of BDD100K with the BSTLD recipe (same code path as bstld_cascade.build, only the
image folder differs) and evaluates the cascade with K = 20. The first stage (runs/bdd_y11n_640_e100) is unchanged.
beta is selected on the BDD100K validation images from {0, 0.5, 1}, as before. Nothing is tuned on the test images.

usage:  python bdd_recipe.py build                       -> data/stage2_bdd_r4
        python bdd_recipe.py eval S2_RUN SUFFIX          -> results/bdd_cascade{SUFFIX}.json, results/preds_bdd_test{SUFFIX}.pkl
"""
import os, sys, json, glob, pickle, random
import numpy as np
import cv2
R = "<PROJECT_ROOT>/Revision_2026"
sys.path.insert(0, f"{R}/code")
os.environ.setdefault("WANDB_DISABLED", "true")
import cascade as C
C.CROP = 160
import cascade_bdd as CB
from ap_eval import evaluate
from predict_cache import predict_list, load_gts

B = f"{R}/data/bdd_tl"
OUT = f"{R}/data/stage2_bdd_r4"
rng = random.Random(0)


def build(scale=1.6, min_side=64, reps=4):
    side_for = lambda w, h: max(scale * max(w, h), min_side)
    for split in ('train', 'val'):
        os.makedirs(f"{OUT}/{split}/images", exist_ok=True)
        os.makedirs(f"{OUT}/{split}/labels", exist_ok=True)
        files = sorted(q.replace(chr(92), "/") for q in glob.glob(f"{B}/{split}/images/*.jpg"))
        n = 0
        for p in files:
            stem = os.path.basename(p).rsplit('.', 1)[0]
            img = cv2.imread(p)
            H, W = img.shape[:2]
            L = CB.labels(p)
            cen = [(x[1] * W, x[2] * H, x[3] * W, x[4] * H, 'pos') for x in L]
            cen.append((rng.uniform(0.05, 0.95) * W, rng.uniform(0.05, 0.6) * H, 12, 28, 'neg'))
            if split == 'train':
                cen.append((rng.uniform(0.05, 0.95) * W, rng.uniform(0.05, 0.6) * H, 12, 28, 'neg'))
            for k, (cx, cy, w, h, kind) in enumerate(cen):
                for r in range(reps if (kind == 'pos' and split == 'train') else 1):
                    jit = 0.12 if (split == 'train' and r > 0) else 0.0
                    ccx = cx + rng.uniform(-jit, jit) * max(w, h) * 1.5
                    ccy = cy + rng.uniform(-jit, jit) * max(w, h) * 1.5
                    sc = 1.0 + (rng.uniform(-0.25, 0.25) if (split == 'train' and r > 0) else 0.0)
                    crop, (x0, y0, s) = C.crop_square(img, ccx, ccy, side_for(w, h) * sc)
                    lab = []
                    for x in L:
                        bx, by, bw, bh = x[1] * W, x[2] * H, x[3] * W, x[4] * H
                        if not (x0 <= bx <= x0 + s and y0 <= by <= y0 + s):
                            continue
                        x1, y1 = max(bx - bw / 2, x0), max(by - bh / 2, y0)
                        x2, y2 = min(bx + bw / 2, x0 + s), min(by + bh / 2, y0 + s)
                        if x2 - x1 < 1.5 or y2 - y1 < 1.5:
                            continue
                        lab.append(f"{int(x[0])} {((x1+x2)/2-x0)/s:.6f} {((y1+y2)/2-y0)/s:.6f} {(x2-x1)/s:.6f} {(y2-y1)/s:.6f}")
                    name = f"{stem}_{k}_{r}"
                    cv2.imwrite(f"{OUT}/{split}/images/{name}.jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    open(f"{OUT}/{split}/labels/{name}.txt", 'w').write("\n".join(lab) + ("\n" if lab else ""))
                    n += 1
        print(split, n, 'crops', flush=True)
    import yaml
    y = {'path': OUT, 'train': 'train/images', 'val': 'val/images', 'test': 'val/images', 'nc': 3,
         'names': ['red-light', 'green-light', 'yellow-light']}
    yaml.safe_dump(y, open(f"{OUT}/stage2.yaml", 'w'), sort_keys=False)


def evaluate_k20(s2_run, suf, s1_run='bdd_y11n_640_e100', topk=20):
    s1 = f"{R}/runs/{s1_run}/weights/best.pt"
    s2 = f"{R}/runs/{s2_run}/weights/best.pt"
    print('weights', s1, s2, 'K', topk, 'suffix', suf, flush=True)
    vf = sorted(g.replace(chr(92), '/') for g in glob.glob(f"{B}/val/images/*.jpg"))
    tf = sorted(g.replace(chr(92), '/') for g in glob.glob(f"{B}/test/images/*.jpg"))
    vgt, tgt = load_gts(vf), load_gts(tf)
    best_b, best_v = None, -1
    for b in (0.0, 0.5, 1.0):
        _, vp = CB.run_cascade_bdd(s1, s2, vf, beta=b, topk=topk)
        v = float(np.mean([evaluate(vp, vgt, [0, 1, 2])[c]['AP50'] for c in (0, 1, 2)]))
        print('val beta', b, round(v, 4), flush=True)
        if v > best_v:
            best_b, best_v = b, v
    base = predict_list(s1, tf)
    _, cp = CB.run_cascade_bdd(s1, s2, tf, beta=best_b, topk=topk)
    pickle.dump({'base': base, 'cascade': cp, 'beta': best_b}, open(f"{R}/results/preds_bdd_test{suf}.pkl", 'wb'))
    res = {'beta': best_b, 'topk': topk, 's1': s1_run, 's2': s2_run, 'baseline': evaluate(base, tgt, [0, 1, 2]),
           'cascade': evaluate(cp, tgt, [0, 1, 2]), 'n_test_images': len(tf)}
    for k in ('baseline', 'cascade'):
        res[k + '_mean_AP50'] = float(np.mean([res[k][c]['AP50'] for c in (0, 1, 2)]))
        res[k + '_mean_AP50_95'] = float(np.mean([res[k][c]['AP50_95'] for c in (0, 1, 2)]))
    json.dump(res, open(f"{R}/results/bdd_cascade{suf}.json", 'w'), indent=1)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if 'mean' in k or k in ('beta', 'topk')})
    for c, n in enumerate(('red', 'green', 'yellow')):
        print(n, 'baseline %.3f -> cascade %.3f' % (res['baseline'][c]['AP50'], res['cascade'][c]['AP50']))


if __name__ == '__main__':
    if sys.argv[1] == 'build':
        build()
    else:
        evaluate_k20(sys.argv[2], sys.argv[3])
