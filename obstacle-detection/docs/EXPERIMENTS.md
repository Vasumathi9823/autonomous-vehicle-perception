# Experiments and Results

All numbers in this page come from the result files in [`traffic-light-cascade/results`](../traffic-light-cascade/results) and from the evaluation protocol below. Public data results are on the **official BSTLD test video**. No results on the new scaled testbed recordings are claimed yet.

## Protocol

| Item | Choice |
|---|---|
| Metric | AP per state at IoU 0.5, mean over red, green, yellow (mAP). IoU 0.5 because a one pixel shift already lowers the IoU of a 5 pixel box below 0.75 |
| Operating threshold | The score at which pooled precision equals 0.9 on the **validation drives**, selected once per system and run, then applied unchanged to the test video. Test precision is reported, not forced to 0.9 |
| Size analysis | Mutually exclusive bins by head width: below 4, 4 to 8, 8 to 11, and 11 px or more. AP per bin with the COCO style ignore rule |
| Uncertainty | Two level block bootstrap: blocks of 150 frames and training runs, 2,000 resamples. Differences are reported with 95 % intervals |
| Runs | Three training runs per baseline and for stage 2. Cascade run `k` = baseline run `k` + stage 2 run `k` |
| Training | Baselines 100 epochs at input widths 640, 960 and 1280. Stage 2 for 50 epochs on 45,484 BSTLD crops (64,724 for BDD100K). Best validation weights kept |

## 1. Accuracy against input width (BSTLD test, mean of three runs)

| System | Input | GFLOPs | mAP | AP < 4 px | AP 4 to 8 px | AP 8 to 11 px | AP ≥ 11 px | Recall 4 to 8 px | Recall all | Test precision |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLO11n | 640 | 3.97 | 0.624 | 0.276 | 0.530 | 0.718 | 0.775 | 0.39 | 0.60 | 0.933 |
| Cascade | 640 | 4.87 | 0.817 | 0.054 | 0.809 | 0.926 | 0.848 | 0.53 | 0.69 | 0.947 |
| YOLO11n | 960 | 8.43 | 0.755 | 0.116 | 0.702 | 0.790 | 0.895 | 0.56 | 0.70 | 0.921 |
| Cascade | 960 | 9.37 | 0.864 | 0.343 | 0.836 | 0.917 | 0.917 | 0.61 | 0.73 | 0.938 |
| YOLO11n | 1280 | 15.21 | 0.857 | 0.451 | 0.819 | 0.904 | 0.964 | 0.61 | 0.74 | 0.932 |
| Cascade | 1280 | 16.11 | 0.888 | 0.331 | 0.861 | 0.947 | 0.942 | 0.61 | 0.74 | 0.942 |
| YOLO11n, P2 head | 1280 | 24.6 | 0.850 | 0.512 | 0.858 | 0.919 | 0.820 | 0.54 | 0.67 | 0.921 |
| Cascade, P2 head | 1280 | 25.4 | 0.891 | 0.354 | 0.867 | 0.952 | 0.921 | 0.57 | 0.69 | 0.937 |

Test set: 13,044 annotated lights (711 below 4 px, 4,955 at 4 to 8 px, 3,388 at 8 to 11 px, 3,990 at 11 px or more).

**Reading the table.**

* At **640 px** the cascade raises the AP of 4 to 8 px heads from 0.530 to 0.809 and their recall by 14.2 points (95 % interval 11.2 to 17.3), in every run.
* At **960 px** the recall gain is significant, and the interval of the AP gain just reaches zero.
* At **1280 px** neither measure changes significantly. AP is higher in every run but the recall differences of the three runs are +1.6, −0.2 and −2.6 points.
* Heads **below 4 px** are hard for every system. None recognized more than 7 % of them at its operating threshold, and the cascade lowers the AP there at the full width (−0.120, interval −0.202 to −0.042).
* The cascade cannot find a light that stage 1 misses. Crops centered on the annotated lights raise the AP of 4 to 8 px heads from 0.842 to 0.905, so the remaining loss on small heads lies in the first stage.

## 2. Accuracy against computation

![Accuracy against computation](../figures/recall_and_accuracy_vs_computation.png)

* Cascade with a 960 px first stage: 9.37 GFLOPs, about **62 %** of the 15.21 GFLOPs of the detector at 1280 px. mAP and recall of 4 to 8 px heads differ from that baseline by less than one point (mAP difference +0.007, interval −0.061 to 0.046). The intervals are wide and no equivalence test was performed, so equivalence is **not** established. At both ends of the size range the cascade is worse (AP −0.108 below 4 px, −0.047 at 11 px or more).
* A larger detector reaches comparable mAP: YOLO11s at 960 px (28.2 GFLOPs) has mAP 0.860 and ranks small heads better than the 960 cascade (AP +0.052, interval 0.022 to 0.085), at three times the computation.
* Relative computation of the 960 cascade (9.37 GFLOPs): 33 % of YOLO11s (28.2) and 38 % of the P2 head detector (24.6). The 640 cascade (4.87 GFLOPs) is 11 % of sliced inference (43.6).

## 3. Where the gain comes from

* **Finding, not reading.** For heads of 4 to 8 px the share of lights not output by the baseline at 640 px is 32 %, against 18 % for the cascade. About 28 % are found below the threshold in both. A wrongly read state above the threshold is under 0.3 %. The cascade gains by recovering lights that were missed, not by correcting states.
* **Full resolution pixels and upsampling both help**, but the ablation cannot separate their shares: the differences are comparable to the variation of the baseline between runs (0.780 to 0.839).

## 4. Transfer check on BDD100K

BDD100K has larger heads (median 12.3 px against 8.6 px for BSTLD) and the cascade gave **no gain** there. It is reported as a transfer check, not as a validation: the word validation is reserved for the data used to set thresholds, and the result is negative.

## 5. Keyframes and corruptions

Temporal propagation with keyframes every `N` frames trades a delay of `(N − 1)/F` seconds against computation. Result files: `bstld_temporal_s16_n*.json`, `next/delay_v4.*`. Corruption tests are in `review_degrade*.py`.

## Recognition distance (assumption flagged)

Using `Z_rec = f · W_h / w*` with `f = 1108.5 px` and an **assumed** head width of 0.35 m, the head width at 80 % recall `w*_0.8` gives (cascade 640: 8.2 px, 47.6 m; baseline 640: 11.2 px, 34.6 m; baseline 1280: 8.6 px, 45.2 m). At 60 km/h the required distance is 45 m, so the requirement `w*_0.8 ≤ 8.6 px` is met in all three runs by the 640 cascade, and in two of three by the 1280 baseline. These distances scale with the assumed head width and are not measured.

## Where each number comes from

| Table | Files |
|---|---|
| Section 1 and 2 | `results/next/v4_numbers.json`, `results/bstld_*_test.json`, `results/bstld_cascade_*.json` |
| Confidence intervals | `results/next/map_ci_fix.json`, `recall48_ci.json`, `cross_ci.json`, `d80_ci.json` |
| Larger detector, P2, sliced inference | `results/next/p2_compare.json`, `bstld_p2_1280_*.json` |
| Where the gain comes from | `results/next/fair_loc_cls.json`, `fair_loc_cls2.json` |
| Temporal | `results/bstld_temporal_*.json`, `results/next/delay_v4.json` |
