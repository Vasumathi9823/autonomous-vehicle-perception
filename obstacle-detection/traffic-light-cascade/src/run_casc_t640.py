"""Inference only: coarse to fine detector whose 640 pixel first stage is the 150 epoch nano detector, so that the first stage
resolution sweep (320, 480, 640, 960) is consistent: every first stage is trained for 150 epochs at the size it runs at.
Second stage unchanged (160 pixel crops).  beta is chosen on the validation fold.  Results: tag v3cascade_t640."""
import os, subprocess

R = r"<PROJECT_ROOT>\Revision_2026"
for k in range(5):
    if os.path.exists(f"{R}/results/v3cascade_t640_f{k}.json"):
        continue
    env = {**os.environ, 'DEFT_DS': 'deft_v3', 'S1_IMGSZ': '640', 'CROP_SIZE': '160', 'PYTHONIOENCODING': 'utf-8', 'WANDB_DISABLED': 'true'}
    rc = subprocess.call(['python', 'EffDet/code/cascade_eval_fold.py', 'v3cascade_t640', f'v3_base_f{k}_e150', f'v3s2s16_f{k}', str(k)], cwd=R, env=env)
    if rc:
        raise SystemExit(f'failed on fold {k}')
