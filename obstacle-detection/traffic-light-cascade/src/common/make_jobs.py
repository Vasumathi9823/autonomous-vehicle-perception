import os, glob
R = r"<PROJECT_ROOT>\Revision_2026"
Q = R + r"\queue"
os.makedirs(Q, exist_ok=True)
for f in glob.glob(Q + r"\*"):
    os.remove(f)
RS = R.replace(chr(92), '/')
BDDY = RS + "/data/bdd_tl/bdd_tl.yaml"
LEAKY = RS + "/data/orig_leaky.yaml"
V = RS + "/data/variants"
jobs = []


def add(n, cmd):
    jobs.append((n, cmd))


for f in (1, 2, 3, 4):
    add(f"010_base_f{f}", f'python code/run_exp.py --name base_y11n_f{f} --fold {f} --epochs 60')
add("020_bdd_640", f'python code/run_exp.py --name bdd_y11n_640 --data-yaml "{BDDY}" --epochs 15 --imgsz 640')
for f in range(5):
    add(f"030_p2_f{f}", f'python code/run_exp.py --name p2_y11n_f{f} --fold {f} --epochs 60 --model code/models/yolo11n-p2.yaml --extra pretrained=yolo11n.pt')
for f in range(5):
    add(f"040_res960_f{f}", f'python code/run_exp.py --name res960_y11n_f{f} --fold {f} --epochs 60 --imgsz 960')
for s in (0, 1):
    add(f"050_leaky_s{s}", f'python code/run_exp.py --name leaky_orig_s{s} --fold 0 --seed {s} --epochs 60 --data-yaml "{LEAKY}"')
for f in range(5):
    add(f"060_bddinit_f{f}", f'python code/wait_for.py results/bdd_y11n_640.json && python code/run_exp.py --name bddinit_y11n_f{f} --fold {f} --epochs 60 --model runs/bdd_y11n_640/weights/best.pt')
for f in range(3):
    add(f"070_ruleparent_f{f}", f'python code/run_exp.py --name ruleparent_y11n_f{f} --fold {f} --epochs 60 --train-list "{V}/rule_parent_f{f}/train.txt"')
    add(f"071_dropparent_f{f}", f'python code/run_exp.py --name dropparent_y11n_f{f} --fold {f} --epochs 60 --train-list "{V}/drop_parent_f{f}/train.txt"')
add("080_bdd_p2", f'python code/run_exp.py --name bdd_y11n_p2_640 --data-yaml "{BDDY}" --epochs 15 --imgsz 640 --model code/models/yolo11n-p2.yaml --extra pretrained=yolo11n.pt')
add("081_bdd_960", f'python code/run_exp.py --name bdd_y11n_960 --data-yaml "{BDDY}" --epochs 15 --imgsz 960')
for n, c in jobs:
    open(f"{Q}/{n}.job", 'w').write(c)
print(len(jobs), 'jobs')
