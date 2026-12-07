#!/usr/bin/env python3
"""RealSense D435 colour camera through the Quanser Video3D driver (already on the QCar TX2; pyrealsense2 is not).

Same driver as pal.utilities.vision.Camera3D (used by main_pid2.py through QCarRealSense), but opened at 1280 x 720
and with exposure, gain and white balance control. Python 3.6.

Quanser takes every property as a value from 0 to 1 and scales it to the camera's own range. The ranges below were
read on the TX2 with `rs-enumerate-devices -o` on 30 Nov 2026 (D435, firmware 05.11.01.100). That the scaling is
linear over these ranges is an ASSUMPTION; `record.py check` measures image brightness against exposure to test it.
"""
import numpy as np
from quanser.multimedia import (Video3D, Video3DStreamType, Video3DProperty, ImageFormat, ImageDataType,
                                MediaError)

W, H, FPS = 1280, 720, 30.0

# camera's own ranges (RGB sensor)
EXPOSURE_RANGE = (1.0, 10000.0)      # unit 0.1 ms, so 100 = 10 ms
GAIN_RANGE = (0.0, 128.0)
WHITE_RANGE = (2800.0, 6500.0)       # kelvin


def _norm(value, rng):
    return float(np.clip((value - rng[0]) / (rng[1] - rng[0]), 0.0, 1.0))


def read_intrinsics(width=W, height=H):
    """Colour intrinsics for width x height from `rs-enumerate-devices -c` (librealsense 2.50, on the TX2).
    Run it while no program has the camera open. Returns {} if the tool or the profile is not found."""
    import re
    import subprocess
    try:
        out = subprocess.check_output(['rs-enumerate-devices', '-c'], stderr=subprocess.STDOUT,
                                      timeout=30).decode('utf-8', 'replace')
    except Exception as e:
        return {'intrinsics_error': str(e)}
    blocks = out.split('Intrinsic of')
    for b in blocks:
        head = b.split('\n', 1)[0]
        if 'Color' in head and ('%dx%d' % (width, height)) in head:
            def num(key):
                m = re.search(key + r'\s*:\s*([-\d.eE]+)', b)
                return float(m.group(1)) if m else None
            coeffs = re.search(r'Coeffs\s*:\s*([-\d.eE\s]+)', b)
            return {'fx': num('Fx'), 'fy': num('Fy'), 'ppx': num('PPX'), 'ppy': num('PPY'),
                    'distortion': [float(x) for x in coeffs.group(1).split()] if coeffs else None,
                    'intrinsics_source': 'rs-enumerate-devices -c'}
    return {'intrinsics_error': 'profile %dx%d colour not found' % (width, height)}


class Camera:
    def __init__(self, width=W, height=H, fps=FPS, device='0'):
        self.width, self.height = width, height
        self.image = np.zeros((height, width, 3), dtype=np.uint8)
        self.video3d = Video3D(device)
        self.stream = self.video3d.stream_open(Video3DStreamType.COLOR, 0, fps, width, height,
                                               ImageFormat.ROW_MAJOR_INTERLEAVED_BGR, ImageDataType.UINT8)
        self.video3d.start_streaming()

    def read(self):
        """Blocks until a new frame. Returns (image copy, timestamp, frame number).
        The timestamp is in milliseconds since 1970 (checked on the TX2), not seconds as Quanser's docstring says."""
        frame = self.stream.get_frame()
        while not frame:
            frame = self.stream.get_frame()
        try:
            frame.get_data(self.image)
            ts = frame.get_timestamp()
            try:
                num = frame.get_number()
            except MediaError:
                num = -1
        finally:
            frame.release()
        return self.image.copy(), ts, num

    def set_props(self, pairs):
        props = np.array([p for p, _ in pairs], dtype=np.int32)
        vals = np.array([v for _, v in pairs], dtype=np.float64)
        self.stream.set_properties(props, len(pairs), vals)

    def set_exposure(self, mode, exposure=100, gain=64, white=4600, settle_frames=45):
        """mode 'auto' or 'fixed'. exposure in 0.1 ms units, gain 0-128, white in kelvin (camera units)."""
        if mode == 'auto':
            self.set_props([(Video3DProperty.ENABLE_AUTO_EXPOSURE, 1.0),
                            (Video3DProperty.ENABLE_AUTO_WHITE_BALANCE, 1.0)])
        else:
            self.set_props([(Video3DProperty.ENABLE_AUTO_EXPOSURE, 0.0),
                            (Video3DProperty.ENABLE_AUTO_WHITE_BALANCE, 0.0)])
            self.set_props([(Video3DProperty.EXPOSURE, _norm(exposure, EXPOSURE_RANGE)),
                            (Video3DProperty.GAIN, _norm(gain, GAIN_RANGE)),
                            (Video3DProperty.WHITE_BALANCE, _norm(white, WHITE_RANGE))])
        for _ in range(settle_frames):
            self.read()

    def intrinsics(self):
        """The Quanser call is broken in the installed library (AttributeError inside video.py), so the
        intrinsics are read from librealsense's own tool before the stream is opened: see read_intrinsics()."""
        return {}

    def close(self):
        try:
            self.set_exposure('auto', settle_frames=0)
        except Exception:
            pass
        try:
            self.video3d.stop_streaming()
            self.stream.close()
            self.video3d.close()
        except MediaError as e:
            print(e.get_error_message())
