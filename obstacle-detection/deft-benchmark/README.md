# DEFT: Detection Benchmark on the Scaled Testbed

**D**riving **E**nvironment for **F**ine grained **T**esting. A dataset and a benchmark that ask a simple question: *does a detector trained on road datasets work on a scaled vehicle, and if not, what fixes it?*

<p align="center">
  <img src="../figures/deft_gt_montage.jpg" width="96%" alt="Twelve annotated frames of the DEFT dataset: intersections, stop signs, pedestrian crossings, a car and traffic light states"><br>
  <sub>Twelve ground truth frames of the DEFT test split. Boxes are colored by class.</sub>
</p>

## Findings

| Question | Result |
|---|---|
| Does zero shot transfer from road datasets work? | **No.** For all 16 combinations of four detector architectures and four source datasets, zero shot mAP at IoU 0.5 on DEFT was below 0.08, even though accuracy on the source dataset was near perfect |
| What predicts transfer? | **Class coverage** of the source dataset predicted transfer more reliably than visual similarity |
| What helps most after fine tuning? | An **automated correction of inconsistent annotations** of the traffic light classes raised traffic light detection more than any architectural modification that was tested (attention modules CBAM and coordinate attention among them) |
| What remains hard? | Small, distant lights: at the testbed image size a lit lamp covers a handful of pixels. This led to the [two stage cascade](../traffic-light-cascade) |

The fine tuned mAP values of the manuscript are not repeated here because of the split issue below. The class balance of the final dataset:

<p align="center"><img src="../figures/deft_class_distribution.png" width="62%" alt="DEFT class distribution"></p>

## Known issue of the version 1 split

An audit found nearly identical frames in both the training and the test part, for example a standing vehicle in one recording and a few frames saved under two project names. **Test scores on the DEFT version 1 split are optimistic.** Zero shot results are not affected. A new recording on a black base track, split by whole drive, will replace this test set. See [`../docs/DATASETS.md`](../docs/DATASETS.md).

## What is in this folder

| Path | Content |
|---|---|
| [`notebooks/`](notebooks) | Benchmark of pretrained detectors (`pre_trained_models*.ipynb`, `benchmark_4x4*.ipynb`), BDD100K training (`BD100K_YOLOV10n_11n.ipynb`), fine tuning and diagnostics (`new_up_OD_code.ipynb`, `new_pretrain.ipynb`), feature visualization (`model_visualization.ipynb`). Roboflow keys were removed, set `ROBOFLOW_API_KEY` in the environment |
| [`configs/`](configs) | `deft_yolo.yaml` and `deft_yolo_cbam.yaml` model definitions (the second adds CBAM attention) |
| [`dataset/`](dataset) | Dataset card, `data.yaml`, 24 sample images with labels. Full dataset: release files, see below |
| [`training-runs/`](training-runs) | Learning curves, precision recall curves, normalized confusion matrices, validation predictions and arguments of the baseline and the attention runs |
| [`diagnostics/`](diagnostics) | Diagnostic figures of an **earlier dataset version before the annotation repair** (class distribution, Grad-CAM, hue histograms, confidence histogram, augmentation preview, per class table). `ablation_table.csv` shows the green light class at 0.0 AP before the repair |
| [`feature-maps/`](feature-maps) | Intermediate feature maps of the detector on DEFT frames |

## Get the dataset

```bash
python ../../scripts/get_deft.py        # from the repository root: scripts/get_deft.py
```

Release files (CC BY 4.0): `DEFT_OD_Dataset_Fixed.zip` (final set) and `DEFT_OD_Dataset_05_03.zip` (earlier annotations of 5 March).

## Why this matters for the cascade

The benchmark showed that data quality and the pixel size of the objects dominate architecture choices on the scaled platform. The cascade is the answer to the second point, and the public data evaluation is the check that the answer is not specific to the testbed.
