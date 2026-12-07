"""(Re)generate the DEFT benchmark queue so that EVERY system is trained on the audited labels (deft_v3) on ALL five grouped folds.

Old v2 screening jobs that have not run are archived in queue_hold/old_v2.  Jobs already running or finished are never touched.
Effective optimisation batch is 64 images for every run (Ultralytics accumulates gradients to nbs = 64), so the micro batch (8 or 16) only
follows GPU memory (two jobs share the 12 GB card) and does not change the training.
Priority = job name order (the worker takes the lowest name first).
"""
import os, glob, shutil
R = "<PROJECT_ROOT>/Revision_2026"
Q = R + "/queue_nano"
OLD = R + "/queue_hold/old_v2"
os.makedirs(OLD, exist_ok=True)
KEEP = ('010_v3base_f', '020_v3s2s16_f')
for d in (Q, R + "/queue_hold"):
    for f in glob.glob(d + "/*.job"):
        if os.path.basename(f).startswith(KEEP):
            continue
        shutil.move(f, OLD + "/" + os.path.basename(f))

E = "set DEFT_DS=deft_v3&& "
S2D = lambda k, tag='s16': f"{R}/data/stage2v4{tag}_f{k}/stage2.yaml"
jobs = {}


def add(name, cmd):
    jobs[name] = cmd


def plain(prefix, tag, k, imgsz=640, batch=16, epochs=60, model=None, extra=None, script='code/run_exp.py', pred_imgsz=None):
    m = f' --model "{model}"' if model else ''
    ex = f' --extra {extra}' if extra else ''
    b = f' --batch {batch}' if batch != 16 else ''
    im = f' --imgsz {imgsz}' if imgsz != 640 else ''
    add(f"{prefix}_{tag}_f{k}", f"python {script} --name v3_{tag}_f{k} --fold {k} --epochs {epochs} --ds deft_v3{im}{b}{m}{ex} && {E}python EffDet/code/predict_fold.py v3{tag} v3_{tag}_f{k} {pred_imgsz or imgsz} {k}")


def s2(prefix, tag, k, data_tag='s16', epochs=40, imgsz=160, model=None, extra=None, variant=None, crop=None, eval_tag=None):
    m = f' --model "{model}"' if model else ''
    ex = f' --extra {extra}' if extra else ''
    cs = f"set CROP_SIZE={crop}&& " if crop else ''
    var = f' {variant}' if variant else ''
    add(f"{prefix}_{tag}_f{k}", f"python code/wait_for.py data/stage2v4{data_tag}_f{k}/stage2.yaml && python code/run_exp.py --name v3{tag}_f{k} --data-yaml \"{S2D(k, data_tag)}\" --epochs {epochs} --imgsz {imgsz} --batch 64{m}{ex} && {E}{cs}python EffDet/code/cascade_eval_fold.py v3cascade_{eval_tag or tag} v3_base_f{k} v3{tag}_f{k} {k}{var}")


# 030 training length check (is 60 epochs enough?  compare with 150 epochs on two folds; the cascade stage 2 with 100 instead of 40 epochs)
for k in (0, 1):
    add(f"030_len_base_f{k}", f"python code/run_exp.py --name v3_base_f{k}_e150 --fold {k} --epochs 150 --ds deft_v3 && {E}python EffDet/code/predict_fold.py v3base_e150 v3_base_f{k}_e150 640 {k}")
    add(f"031_len_s2_f{k}", f"python code/wait_for.py results/v3_base_f{k}_e150.json && python code/run_exp.py --name v3s2s16_f{k}_e100 --data-yaml \"{S2D(k)}\" --epochs 100 --imgsz 160 --batch 64 && {E}python EffDet/code/cascade_eval_fold.py v3cascade_long v3_base_f{k}_e150 v3s2s16_f{k}_e100 {k}")
    add(f"032_len_n960_f{k}", f"python code/run_exp.py --name v3_n960_f{k}_e150 --fold {k} --epochs 150 --ds deft_v3 --imgsz 960 --batch 8 && {E}python EffDet/code/predict_fold.py v3n960_e150 v3_n960_f{k}_e150 960 {k}")
for k in range(5):
    plain('040', 'n960', k, imgsz=960, batch=8)                                   # higher input resolution (usual remedy)
    plain('045', 's640', k, batch=8, model='yolo11s.pt')                          # larger model, same input
    s2('050', 's2s25', k, data_tag='s25', variant='s2.5_m96', eval_tag='s25')     # wider context for stage 2
    s2('051', 's2bdd', k, model='runs/bdd_s2/weights/best.pt', eval_tag='bdd')    # stage 2 initialised on BDD100K crops
    s2('052', 's2c128', k, imgsz=128, crop=128, eval_tag='c128')                  # smaller stage 2 input (cheaper)
    s2('053', 's2c96', k, imgsz=96, crop=96, eval_tag='c96')
    plain('055', 'nwd', k, script='EffDet/code/train_nwd.py')                     # normalised Wasserstein distance loss
    plain('056', 'p2', k, model='code/models/yolo11n-p2.yaml', extra='pretrained=yolo11n.pt')   # extra stride 4 detection layer
    plain('060', 'n1280', k, imgsz=1280, batch=4)
    add(f"062_sliced_f{k}", f"python EffDet/code/sliced_infer_v3.py {k} 0.5 0.33")  # sliced inference on the 640 model
    plain('065', 'y8n', k, model='yolov8n.pt')
    plain('066', 'y26n', k, model='yolo26n.pt')
    plain('067', 'y10n', k, model=f'{R}/../yolov10n.pt')
    plain('068', 'p2spd2', k, model='code/models/yolo11n-p2spd2.yaml', extra='pretrained=yolo11n.pt')
    plain('080', 'm640', k, batch=8, model='yolo11m.pt')
    s2('090', 's2p2', k, model='code/models/yolo11n-p2.yaml', extra='pretrained=yolo11n.pt', eval_tag='p2')

for n, c in sorted(jobs.items()):
    p = f"{Q}/{n}.job"
    if not os.path.exists(p) and not glob.glob(f"{Q}/{n}.*"):
        open(p, 'w').write(c)
print(len(jobs), 'jobs defined;', len(glob.glob(Q + '/*.job')), 'in queue_nano')
