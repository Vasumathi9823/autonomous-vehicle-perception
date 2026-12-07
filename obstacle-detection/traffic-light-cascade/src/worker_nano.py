"""File-based job queue worker (restart-safe). Jobs: Revision_2026/queue/NNN_name.job (one shell command per file).
A worker claims a job by renaming NNN_name.job -> NNN_name.running.<pid>, runs it, then renames to .done / .failed.
On start, stale .running files whose pid is dead are reset to .job.  Run two workers for two GPU streams."""
import os, sys, glob, time, subprocess, re
R = r"<PROJECT_ROOT>\Revision_2026"
Q = R + r"\queue_nano"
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


# These run alone: two of them (or one plus anything) can exceed the 12 GB card, which spills to system memory and stalls.
HEAVY = re.compile(r'^\d+z?_(n960|n960e300|p2|p2spd2|n1280|m640|s640|s1small)_')
NEED_MIB = 6500          # free GPU memory required before a second job starts
SETTLE_S = 240           # the first job must have run this long, so that its memory is already allocated


def free_mib():
    out = subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True)
    return int(out.stdout.split()[0])


def card_free_for(job):
    files = glob.glob(Q + r"\*.running.*")
    running = [os.path.basename(f) for f in files]
    if not running:
        return True
    if HEAVY.match(os.path.basename(job)) or any(HEAVY.match(r) for r in running):
        return False
    if any(time.time() - os.path.getmtime(f) < SETTLE_S for f in files):
        return False
    return free_mib() >= NEED_MIB


reset_stale()
while True:
    jobs = sorted(glob.glob(Q + r"\*.job"))
    if not jobs:
        break
    job = jobs[0]
    if not card_free_for(job):
        time.sleep(60)
        reset_stale()
        continue
    claimed = re.sub(r'\.job$', f'.running.{os.getpid()}', job)
    try:
        os.rename(job, claimed)
        os.utime(claimed)          # modification time = claim time, used by card_free_for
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
