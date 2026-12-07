import os
R = r"<PROJECT_ROOT>\Revision_2026"
Q = R + r"\queue_v2"
os.makedirs(Q, exist_ok=True)
RS = R.replace(chr(92), '/')
BDDY = RS + "/data/bdd_tl/bdd_tl.yaml"
LEAKY = RS + "/data/orig_leaky.yaml"
jobs = []


def add(n, cmd):
    jobs.append((n, cmd))


for f in range(5):
    add(f"010_v2base_f{f}", f'python code/run_exp.py --name v2_base_f{f} --fold {f} --epochs 60')
for f in range(5):
    add(f"015_s2_f{f}", f'python code/run_exp.py --name s2v2_f{f} --data-yaml "{RS}/data/stage2v2_f{f}/stage2.yaml" --epochs 40 --imgsz 160 --batch 64')
for f in range(5):
    add(f"020_v2bddinit_f{f}", f'python code/wait_for.py results/bdd_y11n_640.json && python code/run_exp.py --name v2_bddinit_f{f} --fold {f} --epochs 60 --model runs/bdd_y11n_640/weights/best.pt')
for f in range(5):
    add(f"030_v2p2_f{f}", f'python code/run_exp.py --name v2_p2_f{f} --fold {f} --epochs 60 --model code/models/yolo11n-p2.yaml --extra pretrained=yolo11n.pt')
for f in range(5):
    add(f"040_v2res960_f{f}", f'python code/run_exp.py --name v2_res960_f{f} --fold {f} --epochs 60 --imgsz 960')
for s in (0, 1):
    add(f"050_leaky_s{s}", f'python code/run_exp.py --name leaky_orig_s{s} --fold 0 --seed {s} --epochs 60 --data-yaml "{LEAKY}"')
add("060_bdd_p2", f'python code/run_exp.py --name bdd_y11n_p2_640 --data-yaml "{BDDY}" --epochs 15 --imgsz 640 --model code/models/yolo11n-p2.yaml --extra pretrained=yolo11n.pt')
add("061_bdd_960", f'python code/run_exp.py --name bdd_y11n_960 --data-yaml "{BDDY}" --epochs 15 --imgsz 960')
for n, c in jobs:
    open(f"{Q}/{n}.job", 'w').write(c)
print(len(jobs), 'jobs')
