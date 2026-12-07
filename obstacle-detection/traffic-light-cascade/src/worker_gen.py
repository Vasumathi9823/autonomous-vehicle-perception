"""File-based job queue worker (restart-safe). Jobs: Revision_2026/<queue dir>/NNN_name.job (queue dir = second argument) (one shell command per file).
A worker claims a job by renaming NNN_name.job -> NNN_name.running.<pid>, runs it, then renames to .done / .failed.
On start, stale .running files whose pid is dead are reset to .job.  Run two workers for two GPU streams."""
import os, sys, glob, time, subprocess, re
R = r"<PROJECT_ROOT>\Revision_2026"
Q = R + "/" + (sys.argv[2] if len(sys.argv) > 2 else "queue_nano")
os.makedirs(Q, exist_ok=True)
wid = sys.argv[1] if len(sys.argv) > 1 else '0'


def alive(pid):
    try:
        out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}'], capture_output=True, text=True).stdout
        return str(pid) in out
    except Exception:
        return True


def reset_stale():
    for f in glob.glob(Q + r"\*.running.*"):
        m = re.search(r'\.running\.(\d+)$', f)
        if m and not alive(int(m.group(1))):
            os.rename(f, re.sub(r'\.running\.\d+$', '.job', f))


reset_stale()
while True:
    jobs = sorted(glob.glob(Q + r"\*.job"))
    if not jobs:
        break
    job = jobs[0]
    claimed = re.sub(r'\.job$', f'.running.{os.getpid()}', job)
    try:
        os.rename(job, claimed)
    except OSError:
        continue
    cmd = open(claimed).read().strip()
    name = os.path.basename(job)[:-4]
    log = f"{R}/logs/{name}.log"
    t0 = time.time()
    with open(log, 'w') as fh:
        rc = subprocess.call(cmd, shell=True, stdout=fh, stderr=subprocess.STDOUT, cwd=R,
                             env={**os.environ, 'PYTHONIOENCODING': 'utf-8', 'WANDB_DISABLED': 'true'})
    os.rename(claimed, re.sub(r'\.running\.\d+$', '.done' if rc == 0 else '.failed', claimed))
    open(R + r"\logs\worker_status.txt", 'a').write(f"{time.strftime('%H:%M:%S')} w{wid} {name} rc={rc} {time.time()-t0:.0f}s\n")
