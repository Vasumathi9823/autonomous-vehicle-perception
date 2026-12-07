"""PC side, run once before copying the kit to the Jetson. Fills Jetson_kit/models and the two frame folders.
models/          bstld_n640, bstld_n960, bstld_n1280, bstld_s2s16 (BSTLD), v3_n320 and v3s2s16 (testbed, fold 0)
frames_bstld/    300 consecutive frames of the BSTLD test video (the window with the most annotated lights), JPEG quality 95
frames_testbed/  original (single copy) testbed frames, fold 0 test part first, resized to 1280 x 720, JPEG quality 95. For timing only.
usage (PC): python Jetson_kit/prepare_kit.py
"""
import os, sys, glob, shutil
import cv2
import numpy as np

R = "<PROJECT_ROOT>/Revision_2026"
K = f"{R}/Jetson_kit"
sys.path.insert(0, f"{R}/EffDet/code")
from review_common import test_files
from predict_cache import load_gts

os.makedirs(f"{K}/models", exist_ok=True)
for src, dst in ((f"{R}/runs/bstld_n640/weights/best.pt", 'bstld_n640.pt'), (f"{R}/runs/bstld_n960/weights/best.pt", 'bstld_n960.pt'),
                 (f"{R}/runs/bstld_n1280/weights/best.pt", 'bstld_n1280.pt'), (f"{R}/runs/bstld_s2s16/weights/best.pt", 'bstld_s2s16.pt'),
                 (f"{R}/runs/v3_n320_f0_e150/weights/best.pt", 'v3_n320.pt'), (f"{R}/runs/v3s2s16_f0/weights/best.pt", 'v3s2s16.pt')):
    shutil.copy2(src, f"{K}/models/{dst}")

files = test_files()
gts = load_gts(files)
n = np.array([len(gts[f]) for f in files])
c = np.convolve(n, np.ones(300, int), 'valid')
s = int(np.argmax(c))
os.makedirs(f"{K}/frames_bstld", exist_ok=True)
for i, f in enumerate(files[s:s + 300]):
    cv2.imwrite(f"{K}/frames_bstld/frame_{i:05d}.jpg", cv2.imread(f), [cv2.IMWRITE_JPEG_QUALITY, 95])
print('BSTLD window', s, 'to', s + 300, 'lights', int(c[s]))

test0 = [l.strip() for l in open(f"{R}/data/deft_v3/splits/fold0_test.txt")]
allhd = glob.glob(f"{R}/data/deft_v3/images/deft-hd-images_*.jpg")
stem = lambda p: os.path.basename(p).split('_png')[0]
cnt = {}
for p in allhd:
    cnt[stem(p)] = cnt.get(stem(p), 0) + 1
sel = [p for p in test0 if os.path.basename(p).startswith('deft-hd-images') and cnt.get(stem(p), 0) == 1]
if len(sel) < 300:      # for timing only: add original single copy frames of the other folds (the split does not matter for latency)
    sel += [p.replace(chr(92), '/') for p in allhd if cnt[stem(p)] == 1 and p.replace(chr(92), '/') not in sel]
os.makedirs(f"{K}/frames_testbed", exist_ok=True)
for i, p in enumerate(sorted(sel)[:300]):
    im = cv2.imread(p)
    cv2.imwrite(f"{K}/frames_testbed/frame_{i:05d}.jpg", cv2.resize(im, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])
print('testbed frames', min(len(sel), 300))
