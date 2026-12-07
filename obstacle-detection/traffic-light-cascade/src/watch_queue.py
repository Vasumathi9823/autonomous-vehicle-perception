"""Exit (and so report) when something needs attention in queue_nano:
  - a job failed,
  - a running training has not finished an epoch for STALL minutes, or its last epochs are far slower than its usual epoch,
  - a running job without epochs (inference) is older than 90 minutes,
  - no worker is running,
  - every job with the given prefix is done.
usage: python watch_queue.py PREFIX [STALL_MINUTES]"""
import os, sys, glob, time, re, csv
import numpy as np

R = r"<PROJECT_ROOT>\Revision_2026"
Q = R + r"\queue_nano"
prefix = sys.argv[1]
stall = float(sys.argv[2]) if len(sys.argv) > 2 else 40
failed0 = set(glob.glob(Q + r"\*.failed"))


def check(job):
    """problem text for one running job file, or None"""
    cmd = open(job).read()
    claimed = os.path.getmtime(job)
    m = re.search(r'--name (\S+)', cmd)
    if not m:
        return 'older than 90 minutes' if time.time() - claimed > 90 * 60 else None
    p = f"{R}/runs/{m.group(1)}/results.csv"
    fresh = os.path.exists(p) and os.path.getmtime(p) > claimed
    if not fresh:
        return f'no epoch after {stall:.0f} minutes' if time.time() - claimed > stall * 60 else None
    if os.path.exists(f"{R}/results/{m.group(1)}.json"):
        return None                                    # training finished, prediction running
    t = np.array([float(row['time']) for row in csv.DictReader(open(p))])
    d = np.diff(t)
    if len(d) >= 10:
        usual, recent = np.median(d), d[-3:].mean()
        if recent > max(4 * usual, 150):
            return f'slow: last epochs {recent:.0f} s, usual {usual:.0f} s'
    idle = time.time() - os.path.getmtime(p)
    return f'no epoch for {idle / 60:.0f} minutes' if idle > stall * 60 else None


while True:
    time.sleep(300)
    new_failed = set(glob.glob(Q + r"\*.failed")) - failed0
    if new_failed:
        print('FAILED', [os.path.basename(f) for f in new_failed])
        break
    running = glob.glob(Q + r"\*.running.*")
    if not (glob.glob(Q + rf"\{prefix}*.job") + glob.glob(Q + rf"\{prefix}*.running.*")):
        print('DONE all', prefix)
        break
    if not running:
        time.sleep(180)                                # a worker may be between two jobs
        if not glob.glob(Q + r"\*.running.*"):
            print('NO WORKER RUNNING, jobs left:', len(glob.glob(Q + r'\*.job')))
            break
        continue
    problems = []
    for job in running:
        try:
            why = check(job)
        except (OSError, KeyError, ValueError):
            why = None
        if why:
            problems.append((os.path.basename(job), why))
    if problems:
        print('PROBLEM', problems)
        break
