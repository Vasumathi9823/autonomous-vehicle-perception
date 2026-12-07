<p align="center">
  <img src="assets/hero.svg" alt="Animated banner: a scaled vehicle approaches a traffic light, the detector reads the lit lamp, and the vehicle stops on red and drives on at green" width="100%">
</p>

<h3 align="center">Dynamics and Control Lab · Department of Electrical Engineering · IIT Madras</h3>

<p align="center">
  Perception for autonomous vehicles, developed and tested on a one tenth scale vehicle and checked on public road data.
</p>

---

## What this repository is

Research code, data, figures and demos from a PhD study of **how an autonomous vehicle can see small, distant road objects early enough to act**. The main case is the traffic light: at a safe stopping distance its lit lamp covers only a few pixels of the camera image, while real time detectors process a downsampled image. The work builds a scaled testbed to study this in closed loop and proposes a cheap, measurable remedy, a two stage cascade.

| Project | What it contains | Start here |
|---|---|---|
| **Traffic light recognition by a two stage cascade** | The method, the evaluation protocol, all result files, trained weights, scripts | [`obstacle-detection/traffic-light-cascade`](obstacle-detection/traffic-light-cascade) |
| **DEFT: detection benchmark on the scaled testbed** | A 10 class dataset of the indoor track, a benchmark of detectors and source datasets, annotation repair | [`obstacle-detection/deft-benchmark`](obstacle-detection/deft-benchmark) |
| **Scaled testbed** | Vehicle, camera, programmable traffic light, recording and labelling tools, Jetson benchmark | [`obstacle-detection/scaled-testbed`](obstacle-detection/scaled-testbed) |
| **Lane aware obstacle avoidance** | Detect an obstacle vehicle, decide whether it is in the own lane, then pass or halt | [`obstacle-detection/lane-aware-avoidance`](obstacle-detection/lane-aware-avoidance) |

Everything sits under one folder, [`obstacle-detection/`](obstacle-detection), with its own [README](obstacle-detection/README.md), a [documentation set](obstacle-detection/docs) and a [project web page](https://vasumathi9823.github.io/autonomous-vehicle-perception/).

## The idea in one picture

<p align="center">
  <img src="assets/pipeline.svg" alt="Animated pipeline: camera image, resize, stage 1 finds the signal heads, full resolution crops, stage 2 reads the lamp state, the controller decides stop or go" width="100%">
</p>

A first detector looks at a **downsampled** image and proposes where traffic lights are. A second detector, the same compact network, then reads the **lamp state** on crops taken from the **full resolution** image. Only the few regions that matter get the extra pixels, so accuracy for small lights rises much faster than computation.

<p align="center">
  <img src="obstacle-detection/media/cascade_bstld.gif" alt="Cascade running on consecutive frames of a public driving video. Gray boxes are stage 1 proposals, colored boxes are stage 2 states, the right column shows the 160 by 160 crops" width="92%">
  <br><sub>The cascade on consecutive frames of a public driving video (BSTLD). Gray: stage 1 proposals. Colored: stage 2 states. Right: the 160 × 160 crops that stage 2 reads. Frames from the Bosch Small Traffic Lights Dataset (Behrendt and Novak, 2017), shown downsized for illustration. Fixed display threshold, not a benchmark.</sub>
</p>

## Findings so far

Measured on the Bosch Small Traffic Lights Dataset test video, mean of three training runs, average precision at an intersection over union of 0.5 (details and confidence intervals in [`docs/EXPERIMENTS.md`](obstacle-detection/docs/EXPERIMENTS.md)).

| System | Input width | GFLOPs per frame | mAP | AP, heads 4 to 8 px |
|---|---|---|---|---|
| YOLO11n | 640 | 3.97 | 0.624 | 0.530 |
| **Cascade** | 640 | 4.87 | **0.817** | **0.809** |
| YOLO11n | 960 | 8.43 | 0.755 | 0.702 |
| **Cascade** | 960 | 9.37 | **0.864** | **0.836** |
| YOLO11n | 1280 | 15.21 | 0.857 | 0.819 |
| Cascade | 1280 | 16.11 | 0.888 | 0.861 |

* At 640 pixels the cascade raises recall of signal heads 4 to 8 pixels wide by **14.2 points** (95 % confidence interval 11.2 to 17.3) for **23 % more computation**.
* A cascade with a 960 pixel first stage reached accuracy **comparable** to the 1280 pixel detector (mAP difference +0.007, interval −0.061 to 0.046) with **62 % of its computation**. No equivalence test was run, so equivalence is not claimed.
* It reached a **comparable mAP** with **11 % to 38 %** of the computation of the usual alternatives: a larger network, an added high resolution detection head, and tiled inference.
* **Limits, stated plainly:** at the full 1280 pixel input the recall gain was not significant, and on BDD100K the cascade gave no gain. The cascade gains by **finding more small lights**, not by correcting a wrongly read state.

<p align="center">
  <img src="obstacle-detection/figures/recall_and_accuracy_vs_computation.png" alt="Left: recall against signal head width for the detectors and cascades. Right: mean average precision against computation per frame" width="92%">
</p>

## The scaled testbed

A one tenth scale electric vehicle drives an indoor track with lane markings, stop signs, pedestrian crossings, intersections and a programmable LED traffic light. Physical scaling shrinks objects in the image in the same way distance does on a real road, so the same few pixel problem can be studied repeatably and safely.

<p align="center">
  <img src="obstacle-detection/media/cascade_testbed.gif" alt="Detector output on frames of the scaled testbed: stop signs, crossings, intersections and traffic light states" width="70%">
  <br><sub>Detector output on testbed frames, all object classes in stage 1, light states in stage 2.</sub>
</p>

<p align="center">
  <img src="obstacle-detection/figures/deft_gt_montage.jpg" alt="Montage of twelve annotated frames of the DEFT dataset" width="92%">
  <br><sub>DEFT dataset, annotated frames (ground truth). 10 classes, 2,768 images.</sub>
</p>

## Repository map

```
.
├── assets/                       animated banner and pipeline (SVG)
├── docs/                         project web page (GitHub Pages)
├── scripts/                      dataset download helpers
└── obstacle-detection/
    ├── README.md                 project overview
    ├── docs/                     METHOD, EXPERIMENTS, DATASETS, TESTBED, REPRODUCE
    ├── traffic-light-cascade/    src/, results/, weights/
    ├── deft-benchmark/           notebooks, configs, diagnostics, training runs, dataset card and samples
    ├── scaled-testbed/           recording tools, firmware, Jetson benchmark, sample frames
    ├── lane-aware-avoidance/     notebook and slides
    ├── figures/                  block diagram, result figures, dataset statistics
    └── media/                    animated demos
```

## Data and weights

Full datasets are too large for the repository. The lab's own dataset **DEFT** is published as release files (CC BY 4.0). Public datasets (BSTLD, BDD100K, GTSDB, KITTI) cannot be redistributed, so only download instructions are given. See [`docs/DATASETS.md`](obstacle-detection/docs/DATASETS.md). Trained weights of the cascade (six files, 32 MB) are in [`traffic-light-cascade/weights`](obstacle-detection/traffic-light-cascade/weights).

## Reproducing and extending

[`docs/REPRODUCE.md`](obstacle-detection/docs/REPRODUCE.md) lists the environment, the scripts behind each table, and the known rough edges. Most scripts were written for the original workstation and contain absolute paths, which are marked `<PROJECT_ROOT>`.

## Status

This is active research. The method and the public data evaluation are complete. The closed loop experiments on the scaled testbed (new black base track, new camera and onboard computer) are in preparation, so **no testbed results of the cascade are claimed here**. The DEFT split of version 1 has a known weakness described in [`deft-benchmark`](obstacle-detection/deft-benchmark), so its test scores are optimistic.

## Citation

If you use this work, cite it as in [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button). The accompanying manuscript is in preparation, and its reference will be added here.

## License

Original code and documentation: MIT, see [`LICENSE`](LICENSE). DEFT dataset: CC BY 4.0. The code builds on Ultralytics YOLO (AGPL 3.0), and trained weights derived from it are subject to the AGPL 3.0 terms. BSTLD, BDD100K, KITTI and GTSDB keep their own licenses.
