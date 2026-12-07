# Obstacle and Traffic Light Detection for Autonomous Vehicles

This folder holds the complete work on **detecting small, distant road objects early enough to act**, from the first benchmark on a scaled testbed to the current two stage cascade for traffic lights.

<p align="center">
  <img src="figures/block_diagram.png" alt="Block diagram: scaled vehicle, camera image, resize to 640 or 960, stage 1 YOLO11n with all classes, traffic light decision, proposals, full resolution crop, stage 2 YOLO11n with red, yellow and green, score fusion, decision and control, commands back to the vehicle" width="100%">
  <br><sub>Closed loop system. Stage 1 sees a downsampled image, stage 2 reads full resolution crops, and the commands return to the vehicle. Dashed blue: between keyframes the boxes of one frame are the proposals of the next.</sub>
</p>

## Contents

| Folder | Question it answers | Status |
|---|---|---|
| [`traffic-light-cascade/`](traffic-light-cascade) | Can two identical compact detectors, one to find and one to read, recognize distant traffic lights more cheaply than a bigger detector? | Method and public data evaluation complete |
| [`deft-benchmark/`](deft-benchmark) | How well do detectors trained on road datasets work on a scaled vehicle, and what does it take to fix them? | Benchmark complete, new data collection planned |
| [`scaled-testbed/`](scaled-testbed) | How are images recorded, labelled and timed on the vehicle? | Tools ready, 2026 recording campaign in preparation |
| [`lane-aware-avoidance/`](lane-aware-avoidance) | Is a detected vehicle in my lane, and is there room to pass? | Demonstrated, slides and notebook |
| [`docs/`](docs) | Method, experiments, datasets, testbed, reproduction | |
| [`figures/`](figures), [`media/`](media) | Figures and animated demos used in the pages | |

## The research story

1. **Road trained detectors fail on the scaled vehicle.** A benchmark of four detector families and four source datasets found zero shot transfer to the testbed below 0.08 mAP at IoU 0.5 for every one of 16 configurations, despite near perfect accuracy on their own data (see [`deft-benchmark`](deft-benchmark)). Source datasets that cover the right classes transfer better than those that merely look similar.
2. **Data quality moved the result more than architecture.** Repairing inconsistent annotations of the traffic light classes improved traffic light detection more than any architectural change that was tested.
3. **The hard case is the distant traffic light.** At a safe stopping distance the lit lamp spans a handful of pixels. A real time detector sees a downsampled image, so the lamp can shrink below what the network can read, and the usual remedies (a bigger network, a finer feature map, tiled inference) multiply the computation.
4. **Spend pixels only where lights are.** The cascade finds signal heads in a downsampled image and reads the lamp state on full resolution crops. On public driving data it reaches comparable accuracy to a detector with 1.6 times the computation (a 960 pixel cascade against a 1280 pixel detector) and gives large gains where the input is small (640 pixels).
5. **Measure it where it matters.** The scaled testbed turns the same question into closed loop experiments: how early does the vehicle recognize the light, and does it stop in time?

Honest limits are part of the result. The gain disappears at the full input width and on BDD100K, and it comes from finding more lights, not from reading states better. See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Demos

<p align="center">
  <img src="media/cascade_bstld.gif" width="92%" alt="Two stage cascade on consecutive frames of a public driving video"><br>
  <sub>Two stage cascade on 40 frames of a public driving video (Bosch Small Traffic Lights Dataset, Behrendt and Novak 2017; downsized, for illustration).</sub>
</p>
<p align="center">
  <img src="media/cascade_testbed.gif" width="72%" alt="Detector on the scaled testbed"><br>
  <sub>Detector on scaled testbed frames. Stage 1 finds all classes, stage 2 reads the traffic light state.</sub>
</p>

## Quick start

```bash
git clone https://github.com/Vasumathi9823/autonomous-vehicle-perception.git
cd autonomous-vehicle-perception/obstacle-detection
pip install -r requirements.txt
python traffic-light-cascade/src/demo_cascade.py --frames scaled-testbed/sample-frames --out demo.gif
```

`demo_cascade.py` runs the two stage cascade with the shipped weights and writes an annotated GIF. Full reproduction of the tables is described in [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Datasets

| Dataset | Role | Availability |
|---|---|---|
| **DEFT** (10 classes, 2,768 images, 7,431 instances) | Scaled testbed training and benchmark | Release files of this repository, CC BY 4.0, sample images in [`deft-benchmark/dataset/samples`](deft-benchmark/dataset/samples) |
| BSTLD (Bosch Small Traffic Lights) | Main evaluation of the cascade, official split | Download from the dataset authors, see [`docs/DATASETS.md`](docs/DATASETS.md) |
| BDD100K | Transfer check on a second public dataset | Download from the dataset authors |
| GTSDB, KITTI | Source datasets of the benchmark | Download from the dataset authors |

## How to cite

See [`CITATION.cff`](../CITATION.cff). Please also cite the original dataset papers when you use BSTLD, BDD100K, KITTI or GTSDB.
