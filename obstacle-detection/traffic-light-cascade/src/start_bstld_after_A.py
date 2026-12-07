import subprocess, time, os, glob
R = "<PROJECT_ROOT>/Revision_2026"
while glob.glob(R + "/queue_v2/*.running.*"):
    time.sleep(30)
subprocess.Popen(["python", R + "/EffDet/code/worker_gen.py", "C", "queue_bstld"], cwd=R)
