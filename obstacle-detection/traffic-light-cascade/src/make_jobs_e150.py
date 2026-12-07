"""Queue every plain detector at 150 epochs on all five folds.

The length check (jobs 030 to 034) showed that 60 epochs undertrains the plain detectors (on folds 0 and 1 the 960 pixel model rose from 0.67 to
0.86 LED AP50), while the coarse to fine detector did not change with longer training.  All benchmark systems are therefore retrained.
Unfinished 60 epoch jobs are moved to queue_hold/e60_not_run (kept, not deleted).  Run once, with no worker running.
Priority = job name order."""
import os, glob, shutil, re

R = "<PROJECT_ROOT>/Revision_2026"
Q = R + "/queue_nano"
HOLD = R + "/queue_hold/e60_not_run"
os.makedirs(HOLD, exist_ok=True)

for f in glob.glob(Q + "/*"):
    n = os.path.basename(f)
    if re.match(r'^(056|060|062|065|066|067|068|080)_', n) and (n.endswith('.job') or re.search(r'\.running\.\d+$', n)):
        shutil.move(f, HOLD + "/" + re.sub(r'\.running\.\d+$', '.job', n))

E = "set DEFT_DS=deft_v3&& "
jobs = {}


def plain(prio, tag, k, imgsz=640, batch=16, model=None, extra=None, script='code/run_exp.py', after=''):
    run = f"v3_{tag}_f{k}_e150"
    m = f' --model "{model}"' if model else ''
    ex = f' --extra {extra}' if extra else ''
    jobs[f"{prio}_{tag}_f{k}"] = (f"python {script} --name {run} --fold {k} --epochs 150 --ds deft_v3 --imgsz {imgsz} --batch {batch}{m}{ex}"
                                  f" && {E}python EffDet/code/predict_fold.py v3{tag}_e150 {run} {imgsz} {k}" + after.format(run=run, k=k))


S1_960 = " && " + E + "set S1_IMGSZ=960&& python EffDet/code/cascade_eval_fold.py v3cascade_s1n960e150 {run} v3s2s16_f{k} {k}"
for k in (2, 3, 4):                      # folds 0 and 1 exist already (jobs 032)
    plain('001', 'n960', k, imgsz=960, batch=8, after=S1_960)
for k in range(5):
    plain('002', 's640', k, batch=8, model='yolo11s.pt')
    plain('003', 'p2', k, model='code/models/yolo11n-p2.yaml', extra='pretrained=yolo11n.pt')
    plain('004', 'n1280', k, imgsz=1280, batch=4)
    plain('005', 'nwd', k, script='EffDet/code/train_nwd.py')
    jobs[f"006_sliced_f{k}"] = f"set BASE_SUFFIX=_e150&& python EffDet/code/sliced_infer_v3.py {k} 0.5 0.33"
    plain('007', 'y8n', k, model='yolov8n.pt')
    plain('008', 'y10n', k, model=R + '/../yolov10n.pt')
    plain('009', 'y26n', k, model='yolo26n.pt')
    plain('010', 'm640', k, batch=8, model='yolo11m.pt')
    plain('011', 'p2spd2', k, model='code/models/yolo11n-p2spd2.yaml', extra='pretrained=yolo11n.pt')

for n, c in sorted(jobs.items()):
    p = f"{Q}/{n}.job"
    if not glob.glob(f"{Q}/{n}.*"):
        open(p, 'w').write(c)
print(len(jobs), 'jobs defined;', len(glob.glob(Q + '/*.job')), 'waiting in queue_nano')
