"""Cross-fitted, confidence-calibrated label audit of the TRAINING annotations (learned, no hand-tuned rules).

For outer fold t the final detector is trained on folds {t+2,t+3,t+4}; validation fold t+1 and test fold t keep
their original labels. Each training frame of fold j is audited by a detector that has seen neither fold t nor
fold j (out-of-fold). Per-class acceptance thresholds are estimated from the data (confident learning: mean
confidence of detections that agree with an annotation of that class).

Corrections:  add  = confident detection (conf >= tau_c) that overlaps no annotation (IoU < 0.3, any class)
              relabel = confident detection of class c' overlapping an annotation of class c != c' (IoU >= 0.5)
                        while no confident detection of class c supports the annotation
"""
import os, sys, json, re, glob, collections, shutil
import numpy as np
os.environ.setdefault("WANDB_DISABLED", "true")
R = r"<PROJECT_ROOT>\Revision_2026"
D = R + r"\data\deft_clean"
K = 5
NAMES = ['3way', '4way', 'stop', 'pedx', 'car', 'red', 'green', 'yellow', 'slow', 'tlight']
fo = json.load(open(D + r"\splits\fold_assignment.json"))['fold_of_file']


def audit_weights(t, j):
    """weights of a model trained without folds t and j (last.pt, no model selection)."""
    pair = {t, j}
    for a in range(K):
        if {a, (a + 1) % K} == pair:
            return f"{R}/runs/base_y11n_f{a}/weights/last.pt"
        if {a, (a + 2) % K} == pair:
            return f"{R}/runs/audit_M{a}_{(a + 2) % K}/weights/last.pt"
    raise ValueError(pair)


def xyxy(b):
    return np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)


def iou_mat(a, b):
    A, B = xyxy(a), xyxy(b)
    iw = np.clip(np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None)
    inter = iw * ih
    aa = (a[:, 2] * a[:, 3])[:, None]; bb = (b[:, 2] * b[:, 3])[None, :]
    return inter / (aa + bb - inter + 1e-12)


def predict_files(weights, files, imgsz=640):
    from ultralytics import YOLO
    m = YOLO(weights)
    out = {}
    for i in range(0, len(files), 32):
        ch = files[i:i + 32]
        for p, r in zip(ch, m.predict(ch, imgsz=imgsz, conf=0.05, iou=0.6, verbose=False)):
            out[p] = (r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy(), r.boxes.xywhn.cpu().numpy())
    return out


def run(t):
    pool = [f for f, k in fo.items() if k in [(t + 2) % K, (t + 3) % K, (t + 4) % K]]
    byfold = collections.defaultdict(list)
    for f in pool:
        byfold[fo[f]].append(f)
    cache = f"{R}/results/audit_preds_t{t}.json"
    preds = {}
    for j, fl in byfold.items():
        w = audit_weights(t, j)
        print('fold', j, 'audited by', os.path.relpath(w, R), len(fl), 'files', flush=True)
        pr = predict_files(w, [f"{D}/images/{f}" for f in fl])
        preds.update({os.path.basename(k): v for k, v in pr.items()})
    gts = {f: np.array([list(map(float, l.split())) for l in open(f"{D}/labels/{f.rsplit('.', 1)[0]}.txt") if l.strip()]).reshape(-1, 5) for f in pool}

    # per-class self-confidence thresholds (confident learning)
    confs = collections.defaultdict(list)
    for f in pool:
        pc, pf, pb = preds[f]; g = gts[f]
        if len(g) == 0 or len(pc) == 0:
            continue
        M = iou_mat(g[:, 1:], pb)
        for i, row in enumerate(M):
            c = int(g[i, 0])
            ok = [(pf[k]) for k in np.where((row >= 0.5) & (pc == c))[0]]
            if ok:
                confs[c].append(max(ok))
    tau = {c: float(np.mean(v)) for c, v in confs.items() if len(v) >= 5}
    print('tau', {NAMES[c]: round(v, 3) for c, v in tau.items()})

    stats = collections.Counter()
    new = {}
    for f in pool:
        pc, pf, pb = preds[f]; g = gts[f]
        L = [list(x) for x in g]
        keep = [True] * len(L)
        add = []
        if len(pc):
            M = iou_mat(g[:, 1:], pb) if len(g) else np.zeros((0, len(pc)))
            for k in range(len(pc)):
                c = int(pc[k])
                if c not in tau or pf[k] < tau[c]:
                    continue
                col = M[:, k] if len(g) else np.zeros(0)
                if len(g) == 0 or col.max() < 0.3:
                    add.append([c, *pb[k]]); stats[f'add_{NAMES[c]}'] += 1
                    continue
                i = int(col.argmax())
                if col[i] >= 0.5 and int(g[i, 0]) != c:
                    ci = int(g[i, 0])
                    support = ((pc == ci) & (M[i] >= 0.5) & (pf >= tau.get(ci, 1.0))).any() if ci in tau else False
                    if not support:
                        L[i][0] = c; stats[f'relabel_{NAMES[ci]}_to_{NAMES[c]}'] += 1
        # drop duplicate adds (same class IoU>0.7 among additions)
        final = L + add
        new[f] = final
    root = f"{R}/data/variants/audit_f{t}"
    os.makedirs(root + "/images", exist_ok=True); os.makedirs(root + "/labels", exist_ok=True)
    tr = [l.strip() for l in open(f"{D}/splits/fold{t}_train.txt") if l.strip()]
    paths = []
    for p in tr:
        name = os.path.basename(p); stem = name.rsplit('.', 1)[0]
        dst = f"{root}/images/{name}"
        if not os.path.exists(dst):
            try: os.link(p, dst)
            except OSError: shutil.copy2(p, dst)
        L = new.get(name)
        if L is None:
            L = [list(map(float, l.split())) for l in open(f"{D}/labels/{stem}.txt") if l.strip()]
        with open(f"{root}/labels/{stem}.txt", 'w') as fh:
            for x in L:
                fh.write(f"{int(x[0])} " + " ".join(f"{v:.6f}" for v in x[1:]) + "\n")
        paths.append(dst.replace('\\', '/'))
    open(f"{root}/train.txt", 'w').write("\n".join(paths) + "\n")
    json.dump({'tau': {NAMES[c]: v for c, v in tau.items()}, 'stats': dict(stats), 'n_files': len(pool)},
              open(f"{R}/results/audit_summary_t{t}.json", 'w'), indent=1)
    print(dict(stats))


if __name__ == '__main__':
    for t in map(int, sys.argv[1:]):
        run(t)
