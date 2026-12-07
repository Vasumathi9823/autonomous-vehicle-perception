# Traffic Light Recognition by a Two Stage Cascade

Two identical compact detectors, one to **find** signal heads in a downsampled image and one to **read** the lamp state on full resolution crops.

<p align="center">
  <img src="../media/cascade_bstld.gif" width="92%" alt="Cascade on consecutive frames of a public driving video"><br>
  <sub>Stage 1 proposals (gray), stage 2 states (colored), and the crops stage 2 reads (right). Illustration at a display threshold of 0.30 on the fused score.</sub>
</p>

* Method: [`../docs/METHOD.md`](../docs/METHOD.md)
* Results and protocol: [`../docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md)
* Scripts: [`src/INDEX.md`](src/INDEX.md)

## Folder

| Path | Content |
|---|---|
| `src/` | 135 scripts: data conversion, training, the cascade, evaluation, statistics. `demo_cascade.py` is the standalone demo |
| `results/` | JSON and text results for every table, per run and per system. Large raw prediction files are not included |
| `weights/` | YOLO11n weights: BSTLD baselines at 640, 960 and 1280 pixels, BSTLD stage 2 (`bstld_s2s16.pt`), testbed stage 1 at 320 pixels (`v3_n320.pt`) and testbed stage 2 (`v3s2s16.pt`) |

## Weights

| File | Role | Classes |
|---|---|---|
| `bstld_n640.pt`, `bstld_n960.pt`, `bstld_n1280.pt` | Baseline and stage 1 at the given input width (one training run) | red, green, yellow, off |
| `bstld_s2s16.pt` | Stage 2 on 160 × 160 crops | red, green, yellow, off |
| `v3_n320.pt` | Testbed stage 1 at 320 pixels, all object classes (fold 0) | the 10 DEFT classes |
| `v3s2s16.pt` | Testbed stage 2 on 160 × 160 crops | red-light, green-light, yellow-light |

The weights are derived from Ultralytics YOLO11 and are therefore subject to the **AGPL 3.0** license. The BSTLD weights were trained on data under the BSTLD license (non commercial research).

## Run it

```bash
pip install -r ../requirements.txt
python src/demo_cascade.py --frames ../scaled-testbed/sample-frames --out demo.gif
```

The demo reads a folder of frames, runs stage 1 on the downsampled frame, cuts the crops from the full resolution frame, runs stage 2, fuses the scores and writes an annotated GIF.

## Caveats

* The headline comparison is on one public test video (BSTLD). A second public dataset (BDD100K) gave no gain.
* The gain depends on the input width, and is largest where the input is small.
* The testbed weights come from DEFT version 1, whose test split is optimistic.
