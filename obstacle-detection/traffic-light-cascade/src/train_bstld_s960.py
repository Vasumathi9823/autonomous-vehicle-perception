"""Larger single scale baseline on BSTLD: YOLO11s at 960 pixels, same settings as runs/bstld_n960 (100 epochs, batch 8, nbs 64, seed 0).
Answers the question whether a larger network on the whole frame closes the gap to the two stage detector on small lamps.
usage: python train_bstld_s960.py
"""
import os
os.environ.setdefault("WANDB_DISABLED", "true")
from ultralytics import YOLO

R = "<PROJECT_ROOT>/Revision_2026"
if __name__ == '__main__':
    m = YOLO(f"{R}/yolo11s.pt")
    m.train(data=f"{R}/data/bstld/bstld.yaml", epochs=100, batch=8, imgsz=960, workers=4, seed=0, deterministic=True,
            cos_lr=True, close_mosaic=10, nbs=64, project=f"{R}/runs", name="bstld_s960", exist_ok=False, verbose=False, plots=False)
