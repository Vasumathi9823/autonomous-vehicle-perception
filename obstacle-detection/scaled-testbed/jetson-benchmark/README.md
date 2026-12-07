# Jetson kit: onboard latency for the paper (U5)

Times the configurations of the latency table of the paper on the Jetson Orin Nano with TensorRT FP16 engines.
It reads frames from disk (or records them from the ZED Mini with `grab_frames.py`) and runs inference only.
It never starts the drive software and never talks to the motor controller.

## Contents

| File | What it does |
|---|---|
| `check_env.py` | read only check: JetPack, power mode, Python packages, CUDA, disk. Writes `results/env.json` |
| `bench.py` | times one configuration (`plain` or `two`, key frame interval `--N`), per frame and per stage |
| `run_all.sh` | every configuration of the paper, a sustained run, tegrastats logging, then `summarize.py` |
| `summarize.py` | `results/latency_table.txt` in the layout of the paper table, plus GPU load, RAM, power, temperature |
| `grab_frames.py` | records left images of the ZED Mini (optional, consecutive frames of the real track) |
| `prepare_kit.py` | PC side only, already run: copies the models and the frames into this folder |
| `models/` | YOLO11n weights: BSTLD 640, 960, 1280, second step; testbed first step 320 and second step (fold 0) |
| `frames_bstld/` | 300 consecutive frames of the BSTLD test video (the busiest window) |
| `frames_testbed/` | 75 original testbed frames resized to 1280 x 720 (not consecutive) |

## Steps

1. **SSH key login (once, on the PC).** I cannot type passwords, so please set up a key:
   ```powershell
   ssh-keygen -t ed25519
   ```
   ```powershell
   type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh USER@JETSON_IP "mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys"
   ```
   Then tell me `USER@JETSON_IP`.

2. **Copy the kit (PC, about 110 MB).**
   ```powershell
   scp -r "<PROJECT_ROOT>\Revision_2026\Jetson_kit" USER@JETSON_IP:~/
   ```

3. **Power mode (Jetson, you type sudo).** Note the current mode, then set the mode you use on the track and fix the clocks:
   ```
   sudo nvpmodel -q
   sudo jetson_clocks
   ```
   Report the mode in the paper (for example 15 W or MAXN).

4. **Check (Jetson).** `cd ~/Jetson_kit && python3 check_env.py` must end with `READY`.
   If `ultralytics` or `tensorrt` is missing, the JetPack Python packages are needed (`pip3 install ultralytics` keeps the JetPack torch).

5. **Optional, consecutive frames of the real track (Jetson).** Stop the drive software, place the vehicle so that a signal is in view
   (or push it by hand towards a signal), and record 300 consecutive frames:
   `python3 grab_frames.py --out frames_vehicle --n 300 --every 1`.
   `run_all.sh` uses `frames_vehicle/` for the testbed rows when it exists. This matters for `--N 5`, because the crops follow the
   lights only in consecutive frames.

6. **Run everything (Jetson, 30 to 60 minutes, mostly engine building on the first run).**
   `bash run_all.sh 2>&1 | tee results/run_all.log`

7. **Bring the results back (PC).**
   ```powershell
   scp -r USER@JETSON_IP:~/Jetson_kit/results "<PROJECT_ROOT>\Revision_2026\Jetson_kit\results_jetson"
   ```
   I then replace the blue values U5 of the paper with `results_jetson/latency_table.txt`.

## Notes

- Defaults are the paper settings: top 20 proposals, score floor 0.02, beta 0.5, crop side max(1.6 h, 64), crop 160, second step
  as one dynamic batch of up to 8 crops.
- Latency depends on the architecture, the input size and the number of crops, not on the weights. The BSTLD rows use BSTLD weights
  on BSTLD frames, the testbed rows use the testbed weights on testbed frames.
- Every run discards 20 warm up frames. `--loops 10` repeats the frames for a sustained run; compare its mean with the single pass to
  see throttling.
