#!/bin/bash
# All latency runs of the paper on the Jetson. Run from the Jetson_kit folder:  bash run_all.sh
# Reads frames from disk and runs inference only. Never starts the drive software or the motor controller.
# The first run of each configuration builds its TensorRT engine (several minutes each).
set -e
cd "$(dirname "$0")"
mkdir -p results
python3 check_env.py | tee results/env.txt
TEGRA=0
if command -v tegrastats >/dev/null 2>&1; then tegrastats --interval 500 --logfile results/tegrastats.log & TEGRA=1; fi
B=frames_bstld; T=frames_testbed
[ -d frames_vehicle ] && T=frames_vehicle          # consecutive frames recorded with grab_frames.py, if present

# whole frame detectors (rows "Whole frame, 640 / 960 / 1280" of the latency table)
for q in 640 960 1280; do
  python3 bench.py plain --weights models/bstld_n$q.pt --imgsz $q --frames $B --out results/plain_$q.json
done
# two step on the BSTLD video, first step 640, 960 and 1280, search every frame and every 5th frame
for q in 640 960 1280; do
  # 640 added 30 Nov: the configuration with the clearest accuracy gain
  for N in 1 5; do
    python3 bench.py two --s1 models/bstld_n$q.pt --s1-imgsz $q --s2 models/bstld_s2s16.pt --frames $B --N $N --out results/two_${q}_N${N}.json
  done
done
# testbed configuration used in the closed loop runs: first step 320, search every frame and every 5th frame
for N in 1 5; do
  python3 bench.py two --s1 models/v3_n320.pt --s1-imgsz 320 --s2 models/v3s2s16.pt --frames $T --N $N --out results/testbed_two_320_N${N}.json
done
# sustained run, 10 passes over the frames, for throttling
python3 bench.py two --s1 models/v3_n320.pt --s1-imgsz 320 --s2 models/v3s2s16.pt --frames $T --N 5 --loops 10 --out results/sustained_two_320_N5.json

[ $TEGRA = 1 ] && tegrastats --stop || true
python3 summarize.py
