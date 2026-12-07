# Datasets

| Dataset | Used for | Size | Redistributed here? | Where to get it |
|---|---|---|---|---|
| **DEFT** | Scaled testbed training, benchmark, testbed demo | 2,768 images, 7,431 instances, 10 classes | **Yes**, as release files, CC BY 4.0, plus 24 sample images in the repository | This repository, release `deft-v1` (see below) |
| **BSTLD** (Bosch Small Traffic Lights) | Main training and evaluation of the cascade | 13,044 test lights, heads from 2 to over 30 px | No | Dataset authors (Behrendt and Novak, ICRA 2017). Non commercial research license, available on Zenodo (record 12706046), see `traffic-light-cascade/src/get_bstld.sh` |
| **BDD100K** | Second public dataset, transfer check | 100,000 driving videos with box labels | No | https://bdd-data.berkeley.edu (free registration) |
| **GTSDB** | Source dataset of the DEFT benchmark | German traffic sign detection benchmark | No | Dataset authors |
| **KITTI** | Source dataset of the DEFT benchmark | Road scenes | No | http://www.cvlibs.net/datasets/kitti |

The license of each public dataset forbids or restricts redistribution, so this repository contains **no frames from them except a short qualitative clip** (`media/cascade_bstld.gif`, 40 downsized frames of the BSTLD test video, shown as an illustration with attribution). Weights trained on them are shipped (see [`traffic-light-cascade/weights`](../traffic-light-cascade/weights)).

## DEFT

**D**riving **E**nvironment for **F**ine grained **T**esting. Images recorded by the front camera of a one tenth scale vehicle on an indoor track of about 4 × 6 m with lane markings, stop signs, pedestrian crossings, intersections and LED traffic lights.

| Split | Images | Instances |
|---|---|---|
| train | 1,937 | 5,521 |
| val | 554 | 1,278 |
| test | 277 | 632 |
| **total** | **2,768** | **7,431** |

Classes (YOLO format, `data.yaml`): `3-way-intersection`, `4-way-intersection`, `stop`, `pedestrian-crossing`, `car`, `red-light`, `green-light`, `yellow-light`, `slow`, `traffic-light` (a light whose lit lamp is not resolved).

![DEFT class distribution](../figures/deft_class_distribution.png)

### Get it

```bash
python scripts/get_deft.py            # downloads DEFT_OD_Dataset_Fixed.zip from the release and unpacks it to data/DEFT
```

Release files:

| File | Content |
|---|---|
| `DEFT_OD_Dataset_Fixed.zip` | Final training ready set after annotation repair, YOLO format, `train/val/test` |
| `DEFT_OD_Dataset_05_03.zip` | The same images with the earlier annotations of 5 March, to reproduce the annotation repair experiment |

### Known issue of the version 1 split

An audit of the DEFT version 1 splits found nearly identical frames in both the training and the test part. In one recording the vehicle stood still, so views of the same scene were saved many times, and a few frames occur under two project names. **Treat all test scores on DEFT version 1 as optimistic.** Zero shot results (no training on DEFT) are not affected. A new recording on a black base track, split by whole drive, is planned and will replace the version 1 test set.

## BSTLD and BDD100K conversions

| Script | Purpose |
|---|---|
| `traffic-light-cascade/src/build_bstld.py`, `extract_bstld.py`, `get_bstld.sh` | Convert BSTLD to YOLO format with the states red, green, yellow, off |
| `traffic-light-cascade/src/common/build_bdd_tl.py` | Extract BDD100K traffic lights with a lamp state |
| `traffic-light-cascade/src/build_stage2_v4.py` | Build the 160 × 160 crops for stage 2 |
