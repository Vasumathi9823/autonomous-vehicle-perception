"""Collect results/*.json into results/latency_table.txt in the layout of the paper's latency table, and summarize tegrastats.
usage: python3 summarize.py
"""
import glob, json, os, re

rows = []
for f in sorted(glob.glob('results/*.json')):
    if f.endswith('env.json'):
        continue
    r = json.load(open(f))
    rows.append((os.path.basename(f)[:-5], r.get('mean_ms'), r.get('key_mean_ms'), r.get('p95_ms'), r.get('p99_ms'), r.get('max_ms'), r.get('mean_crops', 0),
                 r.get('stage_first_mean_ms'), r.get('stage_second_mean_ms'), r.get('tensorrt_fp16')))
fmt = lambda v: f"{v:8.2f}" if isinstance(v, (int, float)) and v is not None else f"{'':>8s}"
lines = [f"{'configuration':28s}{'mean':>8s}{'key':>8s}{'p95':>8s}{'p99':>8s}{'max':>8s}{'crops':>8s}{'step1':>8s}{'step2':>8s}  trt"]
for r in rows:
    lines.append(f"{r[0]:28s}" + ''.join(fmt(v) for v in r[1:9]) + f"  {r[9]}")
log = 'results/tegrastats.log'
if os.path.exists(log):
    txt = open(log).read()
    gpu = [int(x) for x in re.findall(r'GR3D_FREQ (\d+)%', txt)]
    ram = [int(x) for x in re.findall(r'RAM (\d+)/\d+MB', txt)]
    pw = [int(x) for x in re.findall(r'VDD_IN (\d+)mW', txt)]
    temps = [float(x) for x in re.findall(r'(?:GPU|gpu)@([\d.]+)C', txt)]
    lines.append('')
    for name, v in (('GPU load %', gpu), ('RAM MB', ram), ('input power mW', pw), ('GPU temperature C', temps)):
        if v:
            lines.append(f"{name:20s} mean {sum(v) / len(v):8.1f}  max {max(v):8.1f}")
open('results/latency_table.txt', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
