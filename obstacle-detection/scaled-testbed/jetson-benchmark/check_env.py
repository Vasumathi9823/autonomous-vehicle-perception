"""Read only check of the Jetson before any timing. Changes nothing. Writes results/env.json.
usage: python3 check_env.py
"""
import json, os, platform, shutil, subprocess, sys


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:
        return f'error: {e}'


env = {'python': sys.version.split()[0], 'machine': platform.machine(), 'platform': platform.platform()}
env['l4t'] = sh('cat /etc/nv_tegra_release 2>/dev/null | head -1')
env['jetpack'] = sh("dpkg-query --show nvidia-jetpack 2>/dev/null")
env['power_mode'] = sh('nvpmodel -q 2>/dev/null')
env['disk_free_gb'] = round(shutil.disk_usage(os.path.expanduser('~')).free / 1e9, 1)
env['memory'] = sh('free -m | head -2')
for mod in ('torch', 'torchvision', 'ultralytics', 'tensorrt', 'cv2', 'numpy', 'onnx'):
    try:
        m = __import__(mod)
        env[mod] = getattr(m, '__version__', 'installed')
    except Exception as e:
        env[mod] = f'MISSING ({type(e).__name__})'
try:
    import torch
    env['cuda_available'] = torch.cuda.is_available()
    env['cuda_device'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
except Exception:
    env['cuda_available'] = False
env['tegrastats'] = shutil.which('tegrastats') or 'not found'
os.makedirs('results', exist_ok=True)
json.dump(env, open('results/env.json', 'w'), indent=1)
for k, v in env.items():
    print(f'{k:16s} {v}')
need = [k for k in ('torch', 'ultralytics', 'tensorrt', 'cv2') if str(env[k]).startswith('MISSING')]
print('\nREADY' if env.get('cuda_available') and not need else f"\nNOT READY: missing {need or 'CUDA'} (see README, section Setup)")
