"""Record frames from the ZED Mini as plain images (left image only), for the latency runs and the testbed figures.
Reads the camera only. It does not start the drive software and does not talk to the motor controller.
The ZED Mini appears as a UVC camera that delivers the left and right images side by side (2560 x 720 for HD720).
usage: python3 grab_frames.py --out frames_testbed --n 300 [--device 0] [--every 3]
"""
import argparse, os, time
import cv2

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='frames_testbed'); ap.add_argument('--n', type=int, default=300)
ap.add_argument('--device', type=int, default=0); ap.add_argument('--every', type=int, default=3, help='keep every k-th frame')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cap = cv2.VideoCapture(a.device)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 2560); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720); cap.set(cv2.CAP_PROP_FPS, 30)
ok, fr = cap.read()
if not ok:
    raise SystemExit('camera not readable; is the drive software holding it? stop it first, or use frames copied from the PC')
print('raw frame', fr.shape)
k = saved = 0
t0 = time.time()
while saved < a.n:
    ok, fr = cap.read()
    if not ok:
        break
    k += 1
    if k % a.every:
        continue
    left = fr[:, :fr.shape[1] // 2] if fr.shape[1] >= 2 * fr.shape[0] else fr
    cv2.imwrite(os.path.join(a.out, f'frame_{saved:05d}.png'), left)
    saved += 1
cap.release()
print(f'saved {saved} frames of {left.shape[1]}x{left.shape[0]} to {a.out} in {time.time() - t0:.0f} s')
