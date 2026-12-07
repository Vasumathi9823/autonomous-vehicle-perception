# Method: Two Stage Cascade for Distant Traffic Lights

## Terms

* **Signal head**: the housing of a traffic light, the box that is annotated in BSTLD and BDD100K.
* **Lamp**: the lit lamp inside the head. Its color (red, yellow, green) is the output the vehicle needs. It is only about 0.55 to 0.75 of the head width.
* **Head width** `w`: the shorter side of the head box in the camera image, in pixels.
* **Stage 1, stage 2**: two detectors of the same architecture (YOLO11n), trained separately.

## Why distance becomes a pixel problem

A camera with focal length `f` pixels sees a head of physical width `W_h` at distance `Z` with width

```
w(Z) = f · W_h / Z            f = 1108.5 px for a 1280 px wide image with a 60° field of view
```

The vehicle must recognize the light before its stopping distance

```
Z_req = v · t_r + v² / (2a)   t_r = 1 s reaction time, a = 0.5 g deceleration
```

At 60 km/h this is 45 m. A head of 0.35 m (**an assumption**, not a measurement) then covers 8.6 px, and the lamp about 5 px. If a detector needs a head of `w*` pixels to recognize the state reliably, the recognition distance is `Z_rec = f · W_h / w*`. A real time detector runs on an image downsampled to 640 or 960 pixels, which shrinks `w` further.

## Architecture

![Block diagram](../figures/block_diagram.png)

**Stage 1** runs a YOLO11n detector on the camera image downsampled to width `q1` (640 or 960, 320 on the testbed). It detects all object classes, so the same pass also serves the other perception modules. The traffic light class decides what goes on: a yes passes the top `K = 20` proposals with score at least `τ1 = 0.02` to stage 2, a no leaves the other classes to the other modules. A low threshold is deliberate, because stage 2 can reject weak proposals but cannot recover a missing one.

**Stage 2** runs a second YOLO11n on a square crop around each proposal, cut from the **full resolution** frame. The crop side is `c = max(1.6 · h_p, 64)` pixels for a proposal of height `h_p`, and the crop is resized to 160 × 160, which upsamples a small crop by up to 2.5 times. Stage 2 is trained on crops of the same construction and classifies the lamp state (red, yellow, green; BSTLD also has an off class).

**Fusion.** Each stage 2 detection gets the score `s = s2 · s1^β`, where `s1` is the score of the proposal that produced it and `β ∈ {0, 0.5, 1}` is chosen on validation data. Class wise non maximum suppression at IoU 0.5 removes duplicates from overlapping crops.

**Temporal propagation.** Stage 1 runs only on **keyframes**, every `N` frames. In between, the fused boxes of frame `t` become the proposals of frame `t+1` and stage 2 recenters each crop on its light, which works because a distant signal moves by only a few pixels per frame. The price is a detection delay of `(N − 1)/F` seconds at frame rate `F`.

**Decision and control.** A stop or go command follows from the fused state and the distance estimate, and steering comes from the lane module. The commands return to the vehicle, which closes the loop.

## Why not simply a bigger detector?

The usual remedies spend more computation on the whole image. The measured costs per frame at 1280 × 720 are in [`EXPERIMENTS.md`](EXPERIMENTS.md): the cascade at a 960 pixel first stage costs 9.37 GFLOPs, against 15.21 for the detector at 1280 pixels, 28.2 for the larger YOLO11s, 24.6 for an added P2 detection head, and 43.6 for sliced inference.

## Implementation notes

* [`traffic-light-cascade/src/fast_cascade.py`](../traffic-light-cascade/src/fast_cascade.py): GPU resident implementation. The frame is uploaded once, stage 1 runs on a resized copy, proposals are cut from the full resolution frame on the GPU with `roi_align`, and all crops go through stage 2 as one batch.
* [`scaled-testbed/jetson-benchmark/bench.py`](../scaled-testbed/jetson-benchmark/bench.py): the same pipeline for timing, with plain and cascade modes and keyframe intervals.
* [`traffic-light-cascade/src/demo_cascade.py`](../traffic-light-cascade/src/demo_cascade.py): a small standalone demo that writes an annotated GIF.
