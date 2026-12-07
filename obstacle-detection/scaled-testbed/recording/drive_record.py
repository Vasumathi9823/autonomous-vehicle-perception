#!/usr/bin/env python3
"""Moving test (E2): the QCar drives itself toward the traffic light while the camera records, then stops by itself.
QCar TX2, Python 3.6. Must run as root like main_pid2.py:

  sudo PYTHONPATH=$PYTHONPATH python3 drive_record.py --session P4_test --light all --state red \
       --speed 0.3 --start-dist 7 --stop-dist 0.8 --steer straight

One process owns the camera, the motors and the lidar, because only one program can open the camera.

What it reuses from your code (imported, the files are not changed):
  - mpc_pid_exp_2/pid/main_pid2.py: SpeedController (feedforward + PI on the tachometer), read_speed(),
    the slope / cross-track steering law and its constants (repeated in lane_steering() below, because in
    main_pid2.py it sits inside main()).
  - mpc_pid_exp_2/common/vision.py: get_midline_metres(), the same lane detector main_pid2.py and main_mpc.py use.
  - pal.products.qcar QCar and QCarLidar, opened as in the lab MPC lidar example

Steering:
  --steer straight  constant wheel angle --trim (default +0.0154 rad: qcar_nmpc_track.py measured a -0.0154 rad
                    offset, the car curves right with a zero command). Put the light at the end of a straight stretch.
  --steer lane      main_pid2.py's lane law on the camera image (resized to vision.FRAME_W x FRAME_H).
                    main_pid2.py drops the lane when the image mean brightness is below its THRESHOLD (150),
                    so lane mode only works with --exposure-mode auto in bright light. It will not work in `dark`.

Distance to the light: start at the --start-dist mark; distance = start - (tachometer speed integrated).
It stops at --stop-dist: throttle cut, then a short gentle brake (negative throttle) while the car still moves.
Lidar scans are saved (lidar.npz) so the true pose can be recomputed afterwards with the lab MPC lidar example

--dry-run: everything runs (camera, vision, lidar, logging) but the throttle is always 0. Do this first.
"""
import argparse, json, math, os, pwd, subprocess, sys, threading, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tb_camera as T
from record import Writer, new_folder, free_gb

VC = '/home/nvidia/Documents/Quanser/SDCS/skills_activities/vehicle_control/mpc_pid_exp_2'
DEFAULT_ROOT = '/home/nvidia/tb_data'          # explicit: under sudo, ~ may be /root
STEER_OFFSET_NMPC = 0.0154                      # rad, from ~/ros2/CLAUDE.md (2026-11-14 gyro fit)
BRAKE_DUTY = -0.02                              # ~0.7 m/s^2 per ~/ros2/CLAUDE.md; NOT tested in this script yet
BRAKE_MAX_S = 1.5


def other_stacks_running():
    pats = ['ros2 launch', 'qcar_nmpc_track', 'mpc_lidar_main', 'main_pid', 'main_mpc', 'lidar_node', 'qcar_node']
    found = []
    for p in pats:
        r = subprocess.run(['pgrep', '-af', p], stdout=subprocess.PIPE, universal_newlines=True)
        found += [l for l in r.stdout.splitlines() if 'drive_record' not in l and 'pgrep' not in l]
    return found


class LidarThread(threading.Thread):
    """Reads the lidar continuously; keeps every scan with the host time, and the latest forward range."""

    def __init__(self, front_half_deg=3.0):
        super().__init__(daemon=True)
        from pal.products.qcar import QCarLidar
        self.lidar = QCarLidar(numMeasurements=384, rangingDistanceMode=2, enableFiltering=True)
        self.half = math.radians(front_half_deg)
        self.scans, self.front, self.run_flag = [], float('nan'), True

    def run(self):
        while self.run_flag:
            self.lidar.read()
            d = np.array(self.lidar.distances, dtype=np.float32).ravel()
            a = np.array(self.lidar.angles, dtype=np.float32).ravel()
            if d.size == 0:
                time.sleep(0.01)
                continue
            self.scans.append((time.time(), a.copy(), d.copy()))
            wrapped = np.arctan2(np.sin(a), np.cos(a))
            sel = (np.abs(wrapped) < self.half) & (d > 0.05)
            # ASSUMPTION: angle 0 is straight ahead (sign 1, offset 0, as in mpc_lidar_main.py's defaults). Check it.
            self.front = float(np.median(d[sel])) if sel.any() else float('nan')

    def stop(self, path):
        self.run_flag = False
        self.join(timeout=2.0)
        try:
            self.lidar.terminate()
        except Exception as e:
            print('lidar terminate:', e)
        if self.scans:
            n = max(len(s[2]) for s in self.scans)
            pad = lambda x: np.pad(x, (0, n - len(x)), constant_values=np.nan)
            np.savez_compressed(path, t=np.array([s[0] for s in self.scans]),
                                angles=np.stack([pad(s[1]) for s in self.scans]),
                                distances=np.stack([pad(s[2]) for s in self.scans]))


class LaneSteering:
    """main_pid2.py's steering law, line for line (see main() there), with its constants read from the module."""

    def __init__(self, P, vision):
        self.P, self.vision = P, vision
        self.slope, self.ei = 0.0, 0.0
        self.ei_lim = (P.EI_LIMIT / P.KI_CROSS_TRACK) if P.KI_CROSS_TRACK > 0.0 else 0.0

    def step(self, img, dt):
        P, vision = self.P, self.vision
        frame = cv2.resize(img, (vision.FRAME_W, vision.FRAME_H))
        midline_m, _, _ = vision.get_midline_metres(frame)
        if float(np.mean(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))) < P.THRESHOLD:
            midline_m = None
        if midline_m is None or len(midline_m) == 0:
            return 0.0, False
        mid_use = midline_m
        sel = midline_m[:, 1] <= P.PREVIEW_MAX_M
        if sel.sum() >= 5:
            mid_use = midline_m[sel]
        mid_x = (mid_use[:, 0] * 100.0).tolist()
        mid_y = (mid_use[:, 1] * 100.0).tolist()
        self.slope = P.smooth_slope(self.slope, P.average_slope(mid_x, mid_y))
        cte = float(np.mean(mid_x)) - P.DESIRED_CENTER
        dt_i = float(np.clip(dt, P.DT_MIN, P.DT_MAX))
        if abs(self.slope) > P.FREEZE_SLOPE:
            ei_new = self.ei
        else:
            ei_new = float(np.clip(self.ei + cte * dt_i, -self.ei_lim, self.ei_lim))
        raw = (-self.slope * P.K_SLOPE) - (cte * P.K_CROSS_TRACK) - (ei_new * P.KI_CROSS_TRACK)
        sat = float(np.clip(raw, -P.STEER_LIMIT, P.STEER_LIMIT))
        if abs(sat - raw) < 1e-9 or (raw > sat and cte > 0.0) or (raw < sat and cte < 0.0):
            self.ei = ei_new
        return (0.0 if math.isnan(sat) else sat), True


def give_to_nvidia(path):
    """Files written as root are handed back to the nvidia user."""
    try:
        pw = pwd.getpwnam('nvidia')
        for d, _, files in os.walk(path):
            os.chown(d, pw.pw_uid, pw.pw_gid)
            for f in files:
                os.chown(os.path.join(d, f), pw.pw_uid, pw.pw_gid)
        os.chown(os.path.dirname(path), pw.pw_uid, pw.pw_gid)
    except Exception as e:
        print('chown:', e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--session', required=True); ap.add_argument('--light', required=True)
    ap.add_argument('--state', required=True, help='red, green, yellow or cycle')
    ap.add_argument('--speed', type=float, required=True, help='target speed m/s (main_pid2 was tuned at 0.3)')
    ap.add_argument('--start-dist', type=float, required=True, help='m from camera lens to light at the start mark')
    ap.add_argument('--stop-dist', type=float, default=0.8, help='m from the light where it stops')
    ap.add_argument('--steer', choices=['straight', 'lane'], default='straight')
    ap.add_argument('--trim', type=float, default=STEER_OFFSET_NMPC, help='rad, straight mode wheel angle')
    ap.add_argument('--fps', type=float, default=10.0)
    ap.add_argument('--max-seconds', type=float, default=None,
                    help='default 1.3 x (start - stop) / speed + 3 s')
    ap.add_argument('--exposure-mode', choices=['auto', 'fixed'], default='fixed')
    ap.add_argument('--exposure', type=int, default=100); ap.add_argument('--gain', type=int, default=64)
    ap.add_argument('--white', type=int, default=4600)
    ap.add_argument('--no-lidar', action='store_true')
    ap.add_argument('--dry-run', action='store_true', help='throttle always 0')
    ap.add_argument('--root', default=DEFAULT_ROOT); ap.add_argument('--min-free-gb', type=float, default=1.0)
    ap.add_argument('--note', default='')
    a = ap.parse_args()

    busy = other_stacks_running()
    if busy:
        raise SystemExit('another QCar program is running, stop it first:\n  ' + '\n  '.join(busy))
    os.makedirs(a.root, exist_ok=True)
    if free_gb(a.root) < a.min_free_gb:
        raise SystemExit('only %.2f GB free at %s: use --root on an SD card or USB disk' % (free_gb(a.root), a.root))

    sys.path[:0] = [os.path.join(VC, 'pid'), VC]
    import main_pid2 as P
    from common import vision
    from pal.products.qcar import QCar

    # Your speed loop, at the requested speed. main_pid2's duty caps (0.12 straight ~0.49 m/s) are raised only in
    # this process so that 0.6 and 1.0 m/s are reachable; main_pid2.py itself is not changed.
    P.V_REF = a.speed
    P.U_MAX = max(P.U_MAX, 1.4 * a.speed / P.K_PLANT)
    P.U_MAX_TURN = max(P.U_MAX_TURN, 1.2 * a.speed / P.K_PLANT)

    intr = T.read_intrinsics()
    info = dict(intr, width=T.W, height=T.H, driver='quanser Video3D', mode='drive_record', **vars(a))
    info.update(date=time.strftime('%Y-%m-%d %H:%M:%S'), V_REF=P.V_REF, U_MAX=P.U_MAX, U_MAX_TURN=P.U_MAX_TURN,
                TACH_TO_MPS=P.TACH_TO_MPS)
    folder = new_folder(a.root, a.session, 'drive_%s_%s_v%s_%s_%s' % (
        a.light, a.state, ('%g' % a.speed).replace('.', 'p'), a.steer, a.exposure_mode))

    # Time limit: if the tachometer distance were wrong, this still stops the car about where it should.
    if a.max_seconds is None:
        a.max_seconds = 1.3 * (a.start_dist - a.stop_dist) / max(a.speed, 0.05) + 3.0
    info['max_seconds'] = a.max_seconds

    cam = car = lid = None
    speed = P.SpeedController()
    lane = LaneSteering(P, vision) if a.steer == 'lane' else None
    leds = np.zeros(8, dtype=int)
    writer = Writer()

    rows, saved, dropped = [], 0, 0
    s, v, duty, steer, lane_ok = 0.0, 0.0, 0.0, 0.0, True
    phase, brake_t0, stop_reason = 'drive', None, 'time'
    t0 = time.time()
    try:
        cam = T.Camera()
        cam.set_exposure(a.exposure_mode, a.exposure, a.gain, a.white)
        car = QCar()
        if not a.no_lidar:
            lid = LidarThread()
            lid.start()
        print('%s: %s steering, %.2f m/s, start %.2f m, stop %.2f m, time limit %.1f s. Ctrl-C stops the car.'
              % ('DRY RUN (throttle 0)' if a.dry_run else 'DRIVING', a.steer, a.speed, a.start_dist, a.stop_dist,
                 a.max_seconds))
        t0 = time.time(); t_prev = t0; next_save = 0.0
        while True:
            img, ts, num = cam.read()
            now = time.time(); dt = now - t_prev; t_prev = now; t = now - t0
            v = P.read_speed(car)
            s += v * float(np.clip(dt, 0.0, P.DT_MAX))
            dist = a.start_dist - s

            if lane is not None:
                steer, lane_ok = lane.step(img, dt)
            else:
                steer = a.trim

            if phase == 'drive':
                u_max = P.U_MAX_TURN if abs(steer) >= P.TURN_THRESHOLD else P.U_MAX
                duty, _ = speed.step(v, u_max, dt)
                if dist <= a.stop_dist:
                    phase, brake_t0, stop_reason = 'brake', now, 'reached stop distance'
                elif t > a.max_seconds:
                    phase, brake_t0, stop_reason = 'brake', now, 'max seconds'
            if phase == 'brake':
                duty = BRAKE_DUTY if (v > 0.05 and now - brake_t0 < BRAKE_MAX_S) else 0.0
                if duty == 0.0:
                    phase = 'stopped'
            if phase == 'stopped':
                duty = 0.0
            if a.dry_run:
                duty = 0.0
                if t > min(a.max_seconds, 15.0):
                    stop_reason = 'dry run time'
                    break
            car.read_write_std(duty, steer, leds)

            if t >= next_save:
                next_save += 1.0 / a.fps
                name = '%05d.png' % saved
                if writer.put(os.path.join(folder, name), img):
                    rows.append('%s,%.3f,%.1f,%d,%.3f,%.4f,%.4f,%.4f,%.4f,%.3f,%d,%s'
                                % (name, now, ts, num, t, dist, v, duty, steer,
                                   lid.front if lid else float('nan'), int(lane_ok), phase))
                    saved += 1
                else:
                    dropped += 1
            if phase == 'stopped' and v < 0.02:
                time.sleep(0.5)
                break
    except KeyboardInterrupt:
        stop_reason = 'ctrl-c'
    except Exception as e:
        stop_reason = 'error: %r' % (e,)
        print(stop_reason)
    finally:
        if car is not None:
            car.read_write_std(0.0, 0.0, leds)
            car.terminate()
        if cam is not None:
            cam.close()
        writer.close()
        if lid:
            lid.stop(os.path.join(folder, 'lidar.npz'))
        with open(os.path.join(folder, 'frames.csv'), 'w') as f:
            f.write('file,host_time_s,camera_time_ms,camera_frame,t_s,dist_odo_m,v_mps,duty,steer_rad,'
                    'lidar_front_m,lane_ok,phase\n' + '\n'.join(rows) + '\n')
        info.update(saved=saved, dropped=dropped, stop_reason=stop_reason, travelled_odo_m=round(s, 3),
                    final_dist_odo_m=round(a.start_dist - s, 3), seconds=round(time.time() - t0, 2))
        with open(os.path.join(folder, 'meta.json'), 'w') as f:
            json.dump(info, f, indent=1, default=str)
        if os.geteuid() == 0:
            give_to_nvidia(folder)
        print('saved %d images, dropped %d, %s, travelled %.2f m -> %s' % (saved, dropped, stop_reason, s, folder))
        print('MEASURE the real distance from lens to light now and add it with --note next time, or write it in '
              'meta.json: it checks the odometry.')


if __name__ == '__main__':
    main()
