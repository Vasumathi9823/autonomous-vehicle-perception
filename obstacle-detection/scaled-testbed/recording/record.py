#!/usr/bin/env python3
"""Record RealSense colour images (1280 x 720) for the traffic light testbed on the QCar TX2 (Python 3.6).
Camera only: it never talks to the motors. Stop every other program that uses the camera first.

Uses the Quanser Video3D driver through tb_camera.py (pyrealsense2 is not installed on the TX2).

  python3 record.py check                                  intrinsics, frame rate, exposure test, free space, snapshot
  python3 record.py static --session P4_test --dist 7 --light all
        car parked: 14 s with automatic exposure, then 14 s with fixed exposure, 3 images per second
  python3 record.py drive --session P4_test --light all --state red --speed 0.6 --seconds 20
        camera only while someone else drives (gamepad, lidar MPC): 10 images per second.
        For a run where the car drives itself on the lane, use drive_record.py instead.

Images go to <root>/<session>/<clip>/ (root default ~/tb_data, or --root /media/.../tb_data for an SD card or USB
disk) with frames.csv and meta.json. Recording stops by itself when less than --min-free-gb is left on the disk.
"""
import argparse, json, os, queue, shutil, threading, time
import numpy as np
import cv2
import tb_camera as T

DEFAULT_ROOT = os.path.expanduser('~/tb_data')


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def new_folder(root, session, name):
    base = os.path.join(root, session, name)
    path, i = base, 2
    while os.path.exists(path):
        path, i = '%s_%d' % (base, i), i + 1
    os.makedirs(path)
    return path


class Writer:
    """Saves PNGs on 3 threads so the camera loop never waits for the disk."""

    def __init__(self, n=3, size=120):
        self.q = queue.Queue(maxsize=size)
        self.threads = [threading.Thread(target=self._run) for _ in range(n)]
        for t in self.threads:
            t.start()

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            cv2.imwrite(item[0], item[1], [cv2.IMWRITE_PNG_COMPRESSION, 1])

    def put(self, path, img):
        try:
            self.q.put_nowait((path, img))
            return True
        except queue.Full:
            return False

    def close(self):
        for _ in self.threads:
            self.q.put(None)
        for t in self.threads:
            t.join()


def record(cam, folder, seconds, fps, info, min_free_gb, extra=None):
    """Saves about `fps` images per second for `seconds`. `extra()` may return a dict of values to log per image."""
    w = Writer()
    period = 1.0 / fps
    rows, saved, dropped, t0, next_t = [], 0, 0, time.time(), 0.0
    keys = None
    stop_reason = 'time'
    try:
        while time.time() - t0 < seconds:
            img, ts, num = cam.read()
            now = time.time() - t0
            if now < next_t:
                continue
            next_t += period
            if saved % 30 == 0 and free_gb(folder) < min_free_gb:
                stop_reason = 'disk nearly full'
                print('STOP: less than %.1f GB free' % min_free_gb)
                break
            name = '%05d.png' % saved
            if not w.put(os.path.join(folder, name), img):
                dropped += 1
                continue
            ex = extra() if extra else {}
            if keys is None:
                keys = sorted(ex.keys())
            rows.append([name, '%.3f' % time.time(), '%.1f' % ts, str(num)] + [str(ex.get(k, '')) for k in keys])
            saved += 1
    except KeyboardInterrupt:
        stop_reason = 'ctrl-c'
    w.close()
    with open(os.path.join(folder, 'frames.csv'), 'w') as f:
        f.write(','.join(['file', 'host_time_s', 'camera_time_ms', 'camera_frame'] + (keys or [])) + '\n')
        f.write('\n'.join(','.join(r) for r in rows) + '\n')
    info = dict(info, saved=saved, dropped=dropped, stop_reason=stop_reason, seconds_recorded=round(time.time() - t0, 2))
    with open(os.path.join(folder, 'meta.json'), 'w') as f:
        json.dump(info, f, indent=1)
    print('saved %d images, dropped %d (%s) -> %s' % (saved, dropped, stop_reason, folder))
    return saved


def measure_fps(cam, n=60):
    cam.read()
    t = time.time()
    for _ in range(n):
        cam.read()
    return n / (time.time() - t)


def check(a, intr):
    os.makedirs(a.root, exist_ok=True)
    print(json.dumps(intr, indent=1))
    cam = T.Camera()
    try:
        cam.set_exposure('auto')
        img, _, _ = cam.read()
        cv2.imwrite(os.path.join(a.root, 'snapshot_auto.png'), img)
        print('auto exposure : %.1f fps, mean brightness %.1f' % (measure_fps(cam), img.mean()))
        cam.set_exposure('fixed', a.exposure, a.gain, a.white)
        img, _, _ = cam.read()
        cv2.imwrite(os.path.join(a.root, 'snapshot_fixed.png'), img)
        print('fixed %.1f ms gain %d: %.1f fps, mean brightness %.1f, %.2f%% pixels saturated'
              % (a.exposure / 10.0, a.gain, measure_fps(cam), img.mean(), 100.0 * (img.max(axis=2) >= 250).mean()))
        for e in (a.exposure // 2, a.exposure * 2):
            cam.set_exposure('fixed', e, a.gain, a.white)
            img, _, _ = cam.read()
            print('  exposure %.1f ms -> mean brightness %.1f (should scale with exposure)' % (e / 10.0, img.mean()))
    finally:
        cam.close()
    print('free space %.2f GB at %s, snapshots snapshot_auto.png and snapshot_fixed.png there' % (free_gb(a.root), a.root))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['check', 'static', 'drive'])
    ap.add_argument('--root', default=DEFAULT_ROOT, help='data folder (SD card / USB disk path if the eMMC is full)')
    ap.add_argument('--session'); ap.add_argument('--light'); ap.add_argument('--note', default='')
    ap.add_argument('--dist', type=float, help='metres from lens to light (static)')
    ap.add_argument('--state', help='red, yellow, green or cycle (drive)')
    ap.add_argument('--speed', type=float, help='m/s (drive)')
    ap.add_argument('--seconds', type=float); ap.add_argument('--fps', type=float)
    ap.add_argument('--exposure', type=int, default=100, help='0.1 ms units: 100 = 10 ms (no tube flicker at 50 Hz)')
    ap.add_argument('--gain', type=int, default=64)
    ap.add_argument('--white', type=int, default=4600)
    ap.add_argument('--exposure-mode', choices=['auto', 'fixed'], default='auto', help='drive only')
    ap.add_argument('--min-free-gb', type=float, default=1.0)
    a = ap.parse_args()
    if a.mode == 'static' and (not a.session or not a.light or a.dist is None):
        ap.error('static needs --session, --light and --dist')
    if a.mode == 'drive' and (not a.session or not a.light or not a.state or a.speed is None):
        ap.error('drive needs --session, --light, --state and --speed')

    intr = T.read_intrinsics()          # before the camera is opened by us
    if a.mode == 'check':
        check(a, intr)
        return
    os.makedirs(a.root, exist_ok=True)
    if free_gb(a.root) < a.min_free_gb:
        raise SystemExit('only %.2f GB free at %s: use --root on an SD card or USB disk' % (free_gb(a.root), a.root))

    info = dict(intr, width=T.W, height=T.H, driver='quanser Video3D', **{k: v for k, v in vars(a).items()})
    info['date'] = time.strftime('%Y-%m-%d %H:%M:%S')
    cam = T.Camera()
    try:
        if a.mode == 'static':
            for mode in ('auto', 'fixed'):
                cam.set_exposure(mode, a.exposure, a.gain, a.white)
                info['exposure_mode'] = mode
                folder = new_folder(a.root, a.session,
                                    'static_d%s_%s_%s' % (('%g' % a.dist).replace('.', 'p'), a.light, mode))
                record(cam, folder, a.seconds or 14, a.fps or 3, info, a.min_free_gb)
        else:
            cam.set_exposure(a.exposure_mode, a.exposure, a.gain, a.white)
            info['exposure_mode'] = a.exposure_mode
            folder = new_folder(a.root, a.session, 'drive_%s_%s_v%s_%s' % (
                a.light, a.state, ('%g' % a.speed).replace('.', 'p'), a.exposure_mode))
            print('recording, start the car now (Ctrl+C stops)')
            record(cam, folder, a.seconds or 20, a.fps or 10, info, a.min_free_gb)
    finally:
        cam.close()


if __name__ == '__main__':
    main()
