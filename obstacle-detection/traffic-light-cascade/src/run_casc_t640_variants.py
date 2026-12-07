"""Inference only: second stage variants (96 and 128 pixel crops, BDD100K crop initialisation) behind the SAME first stage as
v3cascade_t640 (150 epoch nano detector at 640 pixels), so that the ablation rows of the table are consistent."""
import os, subprocess

R = r"<PROJECT_ROOT>\Revision_2026"
for tag, s2, crop, variant in (('v3cascade_t640_c96', 'v3s2c96', 96, []), ('v3cascade_t640_c128', 'v3s2c128', 128, []),
                               ('v3cascade_t640_bdd', 'v3s2bdd', 160, []), ('v3cascade_t640_s25', 'v3s2s25', 160, ['s2.5_m96'])):
    for k in range(5):
        if os.path.exists(f"{R}/results/{tag}_f{k}.json"):
            continue
        env = {**os.environ, 'DEFT_DS': 'deft_v3', 'S1_IMGSZ': '640', 'CROP_SIZE': str(crop), 'PYTHONIOENCODING': 'utf-8', 'WANDB_DISABLED': 'true'}
        rc = subprocess.call(['python', 'EffDet/code/cascade_eval_fold.py', tag, f'v3_base_f{k}_e150', f'{s2}_f{k}', str(k)] + variant, cwd=R, env=env)
        if rc:
            raise SystemExit(f'failed on {tag} fold {k}')
