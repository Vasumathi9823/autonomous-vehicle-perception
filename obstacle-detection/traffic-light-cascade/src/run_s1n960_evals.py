"""Inference only: coarse to fine detector with a 960 pixel first stage, using existing weights (no training).
  v3cascade_s1n960      stage 1 = n960 trained 60 epochs, stage 2 crops of 160 pixels, 5 folds
  v3cascade_s1n960e150  stage 1 = n960 trained 150 epochs, folds 0 and 1 (folds 2 to 4 are chained to their training jobs)
  v3cascade_s1n960_c96  stage 1 = n960 trained 60 epochs, stage 2 crops of 96 pixels, 5 folds
Settings (beta) are chosen on the validation fold inside cascade_eval_fold.py."""
import os, subprocess

R = r"<PROJECT_ROOT>\Revision_2026"
jobs = [('v3cascade_s1n960', f'v3_n960_f{k}', f'v3s2s16_f{k}', k, 160) for k in range(5)]
jobs += [('v3cascade_s1n960e150', f'v3_n960_f{k}_e150', f'v3s2s16_f{k}', k, 160) for k in (0, 1)]
jobs += [('v3cascade_s1n960_c96', f'v3_n960_f{k}', f'v3s2c96_f{k}', k, 96) for k in range(5)]
for tag, s1, s2, k, crop in jobs:
    if os.path.exists(f"{R}/results/{tag}_f{k}.json"):
        continue
    env = {**os.environ, 'DEFT_DS': 'deft_v3', 'S1_IMGSZ': '960', 'CROP_SIZE': str(crop), 'PYTHONIOENCODING': 'utf-8', 'WANDB_DISABLED': 'true'}
    rc = subprocess.call(['python', 'EffDet/code/cascade_eval_fold.py', tag, s1, s2, str(k)], cwd=R, env=env)
    if rc:
        print('FAILED', tag, k, rc, flush=True)
