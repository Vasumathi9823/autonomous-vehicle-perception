"""Train one detector configuration on one DEFT fold and evaluate on the held-out test list.

Usage: python run_exp.py --name base_f0 --fold 0 [--model yolo11n.pt] [--epochs 60] [--imgsz 640]
       [--train-list path.txt] [--seed 0] [--extra key=val ...]
Writes Revision_2026/runs/<name>/ and Revision_2026/results/<name>.json
"""
import os, sys, json, argparse, time
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
import numpy as np
import yaml

R = r"<PROJECT_ROOT>\Revision_2026"
NAMES = ['3-way-intersection', '4-way-intersection', 'stop', 'pedestrian-crossing', 'car',
         'red-light', 'green-light', 'yellow-light', 'slow', 'traffic-light']


def parse_extra(items):
    out = {}
    for it in items or []:
        k, v = it.split('=', 1)
        try:
            v = json.loads(v)
        except Exception:
            pass
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--fold', type=int, default=0)
    ap.add_argument('--model', default='yolo11n.pt')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--train-list', default=None)
    ap.add_argument('--data-yaml', default=None, help='override full data yaml (used for non-DEFT sets)')
    ap.add_argument('--eval-yaml', default=None)
    ap.add_argument('--ds', default='deft_v2', help='dataset folder under data/ (deft_clean = original merged labels, deft_v2 = provenance-corrected)')
    ap.add_argument('--extra', nargs='*')
    a = ap.parse_args()
    os.chdir(R)
    from ultralytics import YOLO
    res_path = f"{R}/results/{a.name}.json"
    if os.path.exists(res_path):
        print('exists, skipping', a.name)
        return
    if a.data_yaml:
        data_yaml = a.data_yaml
    else:
        y = yaml.safe_load(open(f"{R}/data/{a.ds}/splits/fold{a.fold}.yaml"))
        if a.train_list:
            y['train'] = a.train_list
        data_yaml = f"{R}/runs/_yaml/{a.name}.yaml"
        os.makedirs(os.path.dirname(data_yaml), exist_ok=True)
        yaml.safe_dump(y, open(data_yaml, 'w'), sort_keys=False)
    extra = parse_extra(a.extra)
    t0 = time.time()
    model = YOLO(a.model)
    kw = dict(data=data_yaml, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, seed=a.seed, deterministic=True,
              project=f"{R}/runs", name=a.name, exist_ok=True, patience=100, cos_lr=True, plots=False,
              verbose=False, workers=4, amp=True, cache='ram')
    kw.update(extra)
    model.train(**kw)
    train_s = time.time() - t0
    best = f"{R}/runs/{a.name}/weights/best.pt"
    m = YOLO(best)
    ev = a.eval_yaml or data_yaml
    out = {'name': a.name, 'fold': a.fold, 'seed': a.seed, 'model': a.model, 'imgsz': a.imgsz,
           'epochs': a.epochs, 'train_seconds': train_s, 'extra': extra}
    for split in ('test', 'val'):
        r = m.val(data=ev, split=split, imgsz=a.imgsz, conf=0.001, iou=0.6, verbose=False, plots=False,
                  project=f"{R}/runs/_eval", name=f"{a.name}_{split}", exist_ok=True)
        b = r.box
        d = {'mAP50': float(b.map50), 'mAP50_95': float(b.map), 'P': float(b.mp), 'R': float(b.mr)}
        cls_idx = list(b.ap_class_index)
        for i, c in enumerate(cls_idx):
            nm = r.names[c]
            d[f'AP50_{nm}'] = float(b.ap50[i])
            d[f'AP50_95_{nm}'] = float(b.all_ap[i].mean())
        out[split] = d
    json.dump(out, open(res_path, 'w'), indent=1)
    print('DONE', a.name, 'test mAP50 %.4f' % out['test']['mAP50'], 'green %.3f' % out['test'].get('AP50_green-light', float('nan')),
          'time %.0fs' % train_s)


if __name__ == '__main__':
    main()
