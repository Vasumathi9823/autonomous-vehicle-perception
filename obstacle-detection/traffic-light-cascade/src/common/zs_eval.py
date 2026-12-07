"""Zero-shot (ZS) re-evaluation of the 16 original source checkpoints on the corrected, leakage-free DEFT-v2 frames.
A zero-shot model never sees DEFT, so every one of the 1,516 unique source frames is a valid test frame.
Writes results/zs_<arch>_<source>.json and prints a table.  Uses the Ultralytics validator (same protocol as run_exp.py)."""
import os, json, sys
os.environ.setdefault("WANDB_DISABLED", "true")
R = r"<PROJECT_ROOT>\Revision_2026"
B = r"<PROJECT_ROOT>\runs_comparison\detect\benchmark_v2"
D = R + r"\data\deft_v2"
ARCH = ['yolov8n', 'yolov10n', 'yolo11n', 'rtdetr-l']
SRC = ['BDD100K', 'TT100K', 'IDD', 'BFMC']      # TT100K folder holds the GTSDB+STL source (see memory: TT100K proxy)


def make_all_yaml():
    files = []
    for t in range(5):
        files += [l.strip() for l in open(f"{D}/splits/fold{t}_test.txt") if l.strip()]
    assert len(files) == len(set(files))
    open(f"{D}/splits/all_frames.txt", 'w').write("\n".join(files) + "\n")
    names = ['3-way-intersection', '4-way-intersection', 'stop', 'pedestrian-crossing', 'car', 'red-light', 'green-light',
             'yellow-light', 'slow', 'traffic-light']
    y = f"path: {D.replace(chr(92), '/')}\ntrain: splits/all_frames.txt\nval: splits/all_frames.txt\ntest: splits/all_frames.txt\nnc: 10\nnames:\n" + "".join(f"- {n}\n" for n in names)
    open(f"{D}/all_frames.yaml", 'w').write(y)
    return f"{D}/all_frames.yaml", len(files)


if __name__ == '__main__':
    from ultralytics import YOLO, RTDETR
    yaml, n = make_all_yaml()
    print('frames', n)
    for a in ARCH:
        for s in SRC:
            out = f"{R}/results/zs_{a}_{s}.json"
            if os.path.exists(out):
                continue
            w = f"{B}/{a}/{s}/source_train/weights/best.pt"
            m = (RTDETR if a == 'rtdetr-l' else YOLO)(w)
            r = m.val(data=yaml, split='test', imgsz=640, conf=0.001, iou=0.6, verbose=False, plots=False, workers=0, batch=16,
                      project=f"{R}/runs/_eval", name=f"zs_{a}_{s}", exist_ok=True)
            b = r.box
            d = {'mAP50': float(b.map50), 'mAP50_95': float(b.map), 'P': float(b.mp), 'R': float(b.mr)}
            for i, c in enumerate(b.ap_class_index):
                d[f'AP50_{r.names[c]}'] = float(b.ap50[i])
            json.dump({'arch': a, 'source': s, 'n_frames': n, 'test': d}, open(out, 'w'), indent=1)
            print(a, s, round(d['mAP50'], 3), flush=True)
