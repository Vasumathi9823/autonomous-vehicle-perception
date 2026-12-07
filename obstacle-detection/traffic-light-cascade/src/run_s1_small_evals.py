"""Inference only: how small can the first stage input be?  Existing weights (stage 1 trained at 640 pixels, 60 epochs), no training.
Stage 1 input of 320 or 480 pixels, stage 2 crops of 160 or 96 pixels, all five folds.  beta is chosen on the validation fold."""
import os, subprocess

R = r"<PROJECT_ROOT>\Revision_2026"
jobs = []
for s1 in (480, 320):
    for crop, s2 in ((160, 's2s16'), (96, 's2c96')):
        tag = f'v3cascade_s1_{s1}' + ('' if crop == 160 else '_c96')
        jobs += [(tag, s1, f'v3_base_f{k}', f'v3{s2}_f{k}', k, crop) for k in range(5)]
for tag, size, s1, s2, k, crop in jobs:
    if os.path.exists(f"{R}/results/{tag}_f{k}.json"):
        continue
    env = {**os.environ, 'DEFT_DS': 'deft_v3', 'S1_IMGSZ': str(size), 'CROP_SIZE': str(crop), 'PYTHONIOENCODING': 'utf-8', 'WANDB_DISABLED': 'true'}
    rc = subprocess.call(['python', 'EffDet/code/cascade_eval_fold.py', tag, s1, s2, str(k)], cwd=R, env=env)
    if rc:
        print('FAILED', tag, k, rc, flush=True)
