# Reproduction Guide

Read this first: the scripts come from a working research folder. They run, but **they were not re-run from a clean checkout of this repository**. Paths that point to the original workstation are replaced by `<PROJECT_ROOT>`, and you must set them to your own folders.

## Environment

The results were produced with

| Package | Version |
|---|---|
| Python | 3.10 |
| PyTorch | 2.7.1 with CUDA 12.8 |
| Ultralytics | 8.4.56 |
| OpenCV | 4.10 |
| NumPy | 1.26 |
| Matplotlib | 3.10 |
| GPU | NVIDIA GeForce RTX 3080 Ti, 12 GB |

```bash
pip install -r requirements.txt
```

The Jetson TX2 needs a separate setup (Python 3.6, JetPack 4.4). Ultralytics requires Python 3.8 or newer, so the TX2 side uses exported engines or an older runtime. See [`scaled-testbed/jetson-benchmark`](../scaled-testbed/jetson-benchmark).

## 1. Quick demo (no datasets needed)

```bash
python traffic-light-cascade/src/demo_cascade.py --frames scaled-testbed/sample-frames --out demo.gif
```

## 2. The cascade on BSTLD: map of the scripts

The experiments were run as many separate jobs on the workstation, not as one pipeline script, so this is a map and not a one command recipe. [`traffic-light-cascade/src/INDEX.md`](../traffic-light-cascade/src/INDEX.md) gives the first documentation line of all 135 scripts.

| Step | Scripts |
|---|---|
| Get and convert BSTLD (non commercial research license, Zenodo record 12706046) | `get_bstld.sh`, `extract_bstld.py`, `build_bstld.py` |
| BDD100K traffic light states | `common/build_bdd_tl.py`, `bdd_recipe.py` |
| Train baselines (three seeds) and retrain with changed settings | `train_from_args.py`, `train_bstld_s960.py` (YOLO11s at 960), `train_nwd.py`, `make_jobs_v3.py` and the queue scripts for the job lists |
| Stage 2 crops and training | `build_stage2_v4.py` (testbed crops), `train_s2_m1.py` (ablation without enlargement) |
| Run the cascade | `bstld_cascade.py` (research implementation), `fast_cascade.py` (GPU resident), `cascade_variants.py` |
| Operating thresholds on the validation drives | `valthr_eval3.py`, `valthr_cross.py` |
| Confidence intervals and the table numbers | `review_stats.py`, `v4_numbers.py`, `map_ci_fix.py`, `recall48_ci.py`, `d80_ci.py`, `cross_ci.py` |
| Alternatives | `p2_compare.py` (P2 head), `sliced_infer.py` (tiled inference) |
| Ablation, corruptions, keyframes | `review_ablation*.py`, `review_degrade*.py`, `bstld_temporal.py`, `delay_v4.py` |
| Where the gain comes from | `fair_loc_cls.py`, `fair_loc_cls2.py` |

To check a table without retraining, read the matching result file listed at the end of [`EXPERIMENTS.md`](EXPERIMENTS.md).

## 3. The DEFT benchmark

Notebooks in [`deft-benchmark/notebooks`](../deft-benchmark/notebooks) run the pretrained model benchmark and the fine tuning. They read the Roboflow key from the environment:

```bash
export ROBOFLOW_API_KEY=your_key      # PowerShell: $env:ROBOFLOW_API_KEY = "your_key"
```

Training configurations (`configs/deft_yolo.yaml`, `deft_yolo_cbam.yaml`) and the run artifacts of the attention experiments are in `deft-benchmark/training-runs`.

## 4. Figures

`obstacle-detection/figures` and `media` were produced by the scripts listed in [`tools/`](../tools). They need the shipped weights and, for the BSTLD clip, the BSTLD frames.

## 5. Known rough edges

* Hard coded paths in most scripts, see above.
* Some scripts import helper modules from `src/common` through `sys.path`.
* Result files contain the metrics that the tables are built from, so the tables can be checked without retraining (see "Where each number comes from" in [`EXPERIMENTS.md`](EXPERIMENTS.md)).
* DEFT version 1 test scores are optimistic, see [`DATASETS.md`](DATASETS.md).
