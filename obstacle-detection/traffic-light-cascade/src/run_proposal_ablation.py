"""Inference only: is the housing class the reason a small first stage works?  Same weights as v3cascade_t320 and v3cascade_t640,
but stage 2 receives only the proposals of the colour classes (led_only) or only those of the housing class (housing_only)."""
import os, subprocess

R = r"<PROJECT_ROOT>\Revision_2026"
for size, s1 in ((320, 'v3_n320_f{k}_e150'), (640, 'v3_base_f{k}_e150')):
    for variant in ('led_only', 'housing_only'):
        tag = f'v3cascade_t{size}_{variant}'
        for k in range(5):
            if os.path.exists(f"{R}/results/{tag}_f{k}.json"):
                continue
            env = {**os.environ, 'DEFT_DS': 'deft_v3', 'S1_IMGSZ': str(size), 'CROP_SIZE': '160', 'PYTHONIOENCODING': 'utf-8', 'WANDB_DISABLED': 'true'}
            rc = subprocess.call(['python', 'EffDet/code/cascade_eval_fold.py', tag, s1.format(k=k), f'v3s2s16_f{k}', str(k), variant], cwd=R, env=env)
            if rc:
                raise SystemExit(f'failed on {tag} fold {k}')
