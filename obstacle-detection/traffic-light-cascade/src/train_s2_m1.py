"""Second step trained without enlargement: crops of side max(1.6 h, 160) native pixels (magnification at most 1), otherwise identical to
runs/bstld_s2s16 (50 epochs, batch 64, 160 pixels, seed 0). Crops are built by  python bstld_cascade.py build 1.6 160 m1.
Used by review_ablation.py bstld_s2m1 to test whether the enlargement of the lamp, and not only the native pixels, carries the gain.
"""
import os
os.environ.setdefault("WANDB_DISABLED", "true")
from ultralytics import YOLO

R = "<PROJECT_ROOT>/Revision_2026"
if __name__ == '__main__':
    YOLO(f"{R}/yolo11n.pt").train(data=f"{R}/data/bstld_s2_m1/stage2.yaml", epochs=50, batch=64, imgsz=160, workers=4, seed=0,
                                  deterministic=True, cos_lr=True, close_mosaic=10, nbs=64, project=f"{R}/runs", name="bstld_s2m1",
                                  exist_ok=False, verbose=False, plots=False)
