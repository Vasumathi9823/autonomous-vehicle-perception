import subprocess, time, glob
R = "<PROJECT_ROOT>/Revision_2026"
while glob.glob(R + "/queue_bstld/*.job") or glob.glob(R + "/queue_bstld/*.running.*"):
    time.sleep(60)
subprocess.Popen(["python", R + "/EffDet/code/worker_nano.py", "A"], cwd=R)
