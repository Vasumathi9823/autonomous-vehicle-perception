# Scaled Testbed

A one tenth scale vehicle on an indoor track, used to study perception and control with controllable lighting, repeatable runs and no risk.

<p align="center"><img src="../figures/scaled_vehicle.jpg" width="38%" alt="The scaled vehicle with camera and onboard computer"></p>

## Why a scaled testbed helps full scale research

An object of fixed size occupies a number of pixels that falls with distance. At one tenth scale, the same pixel count occurs at one tenth of the distance, so the **few pixel regime of distant traffic lights can be reproduced in a room**. The track is not a road: it does not reproduce weather, traffic or full scale vehicle dynamics. What transfers is the **perception problem of small objects** and the measurement method, and the public data evaluation in [`EXPERIMENTS.md`](EXPERIMENTS.md) is the bridge to real road images.

## Hardware

| Part | Earlier recordings (DEFT) | 2026 recording campaign |
|---|---|---|
| Vehicle | One tenth scale electric vehicle | Quanser QCar |
| Camera | ZED Mini stereo camera | Intel RealSense D435, color 1280 × 720 at 30 frames per second |
| Onboard computer | Jetson Orin Nano (target) | Jetson TX2 (JetPack L4T R32.4.3, Python 3.6) |
| Traffic light | LED traffic light | Programmable LED traffic light, red, yellow and green, microcontroller sketch in [`firmware`](../scaled-testbed/firmware/traffic_light_cycle) |
| Track | About 4 × 6 m, lanes, stop signs, crossings, intersections | Black base track (planned), 7 m straight approach to the light |

## Software in this repository

| Tool | Purpose |
|---|---|
| [`recording/record.py`](../scaled-testbed/recording/record.py) | Camera only recorder: `check` (intrinsics, frame rate, exposure test, disk space), `static` (parked car, auto and fixed exposure), `drive` (camera only while someone else drives). Writes `frames.csv` and `meta.json` per clip |
| [`recording/drive_record.py`](../scaled-testbed/recording/drive_record.py) | Moving test: the vehicle drives itself toward the light on a straight or lane following law and stops by itself |
| [`recording/tb_camera.py`](../scaled-testbed/recording/tb_camera.py) | RealSense D435 access through the Quanser Video3D driver with exposure, gain and white balance control |
| [`recording/pilot_check.py`](../scaled-testbed/recording/pilot_check.py) | Quality check of a session on the PC: dropped frames, exposure range, lit lamp colour and diameter, saturation, focus, flicker, banding |
| [`recording/label_marks.py`](../scaled-testbed/recording/label_marks.py) | Cheap labelling of the static grid: one labelled image per floor mark, copied to all clips of that mark |
| [`firmware/traffic_light_cycle`](../scaled-testbed/firmware/traffic_light_cycle) | Traffic light cycle: red 4 s, yellow 4 s, green 4 s, off 1 s, or hold a state over the serial port. Lamps are switched fully on or off so they do not flicker on camera |
| [`jetson-benchmark`](../scaled-testbed/jetson-benchmark) | Onboard latency of plain and cascade detectors, per stage, with TensorRT FP16 engines |

The recording scripts never talk to the motor controller except `drive_record.py`, which reuses the lab's own drive code and must be run by the operator.

## Experiments planned on the track

1. **Pilot check** of image quality, exposure and lamp visibility (`pilot_check.py`).
2. **Static grid**: the parked vehicle at marked distances, lamp states and lighting settings, labelled once per mark (`label_marks.py`).
3. **Moving test**: the vehicle approaches the light on its own and stops (`drive_record.py`). The measured quantity is the distance at which the light is first read correctly, compared between a plain detector and the cascade.

## Status

The tools are written. The 2026 campaign has not produced recordings or results yet, and **no testbed result of the cascade is claimed in this repository**. The onboard latency values obtained earlier for an Orin Nano do not apply to the TX2 and must be measured again.
