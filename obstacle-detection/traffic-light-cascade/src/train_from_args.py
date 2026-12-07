"""Retrain a finished run with exactly its own settings, changing only what is given on the command line.

The settings are read from runs/<ORIG>/args.yaml (every training argument Ultralytics stored for that run),
so a new seed or a full length schedule differs from the original in that one value only.

usage:  python train_from_args.py ORIG NEW_NAME key=value [key=value ...]
        python train_from_args.py bstld_n640 bstld_n640_seed1 seed=1
        python train_from_args.py bdd_y11n_640 bdd_y11n_640_e100 epochs=100
"""
import os, sys, json
os.environ.setdefault("WANDB_DISABLED", "true")
import yaml
from ultralytics import YOLO

R = "<PROJECT_ROOT>/Revision_2026"
DROP = ('save_dir', 'resume', 'mode', 'task', 'name', 'project', 'exist_ok')

if __name__ == '__main__':
    orig, new = sys.argv[1], sys.argv[2]
    if os.path.exists(f"{R}/runs/{new}/weights/last.pt"):
        sys.exit(f"{new} exists already, not overwritten")
    a = yaml.safe_load(open(f"{R}/runs/{orig}/args.yaml"))
    for kv in sys.argv[3:]:
        k, v = kv.split('=', 1)
        try:
            v = json.loads(v)
        except Exception:
            pass
        a[k] = v
    model = a.pop('model')
    if not os.path.isabs(model):
        model = f"{R}/{model}"
    for k in DROP:
        a.pop(k, None)
    a = {k: v for k, v in a.items() if v is not None}
    if a.get('cache') in ('False', 'false'):
        a['cache'] = False
    print('train', new, 'from', orig, 'model', model, {k: a[k] for k in ('data', 'epochs', 'batch', 'imgsz', 'seed') if k in a})
    YOLO(model).train(project=f"{R}/runs", name=new, exist_ok=False, **a)
    print('DONE', new)
