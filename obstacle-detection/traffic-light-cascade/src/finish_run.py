"""Complete the post-training step of code/run_exp.py for a run whose training finished but whose final validation was interrupted (power cut).
usage: python finish_run.py RUN_NAME FOLD [imgsz]   -> results/<RUN_NAME>.json (same fields as run_exp.py)"""
import os, sys, json
os.environ.setdefault("WANDB_DISABLED", "true")
R = r"<PROJECT_ROOT>\Revision_2026"
def main():
    from ultralytics import YOLO
    name, fold = sys.argv[1], int(sys.argv[2]); imgsz = int(sys.argv[3]) if len(sys.argv) > 3 else 640
    data_yaml = f"{R}/runs/_yaml/{name}.yaml"
    if not os.path.exists(data_yaml):
        import yaml
        y = yaml.safe_load(open(f"{R}/data/deft_v2/splits/fold{fold}.yaml"))
        os.makedirs(os.path.dirname(data_yaml), exist_ok=True); yaml.safe_dump(y, open(data_yaml, 'w'), sort_keys=False)
    m = YOLO(f"{R}/runs/{name}/weights/best.pt")
    out = {'name': name, 'fold': fold, 'imgsz': imgsz, 'note': 'final validation completed after a power interruption; training itself had finished (60 epochs)'}
    for split in ('test', 'val'):
        r = m.val(data=data_yaml, split=split, imgsz=imgsz, conf=0.001, iou=0.6, verbose=False, plots=False, project=f"{R}/runs/_eval", name=f"{name}_{split}", exist_ok=True)
        b = r.box
        d = {'mAP50': float(b.map50), 'mAP50_95': float(b.map), 'P': float(b.mp), 'R': float(b.mr)}
        for i, c in enumerate(list(b.ap_class_index)):
            d[f'AP50_{r.names[c]}'] = float(b.ap50[i]); d[f'AP50_95_{r.names[c]}'] = float(b.all_ap[i].mean())
        out[split] = d
    json.dump(out, open(f"{R}/results/{name}.json", 'w'), indent=1)
    print('DONE', name, 'test mAP50 %.4f' % out['test']['mAP50'])


if __name__ == '__main__':
    main()
