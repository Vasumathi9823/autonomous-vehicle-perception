# Scaled Testbed Tools

Tools for recording, checking, labelling and timing on the one tenth scale vehicle (Quanser QCar with an Intel RealSense D435 and a Jetson TX2). Background and hardware: [`../docs/TESTBED.md`](../docs/TESTBED.md).

<p align="center">
  <img src="../figures/testbed_signal_heads.png" width="96%" alt="The scaled vehicle and three testbed frames with signal heads of 53, 101 and 67 pixels, each with the crop that stage 2 reads">
  <br><sub>The scaled vehicle and testbed frames with the signal head and the crop that stage 2 reads (red, green, yellow).</sub>
</p>

| Folder | Content |
|---|---|
| [`recording/`](recording) | `record.py` (camera only recorder), `drive_record.py` (self driving approach and stop), `tb_camera.py` (D435 through the Quanser Video3D driver), `pilot_check.py` (session quality check on the PC), `label_marks.py` (label once per floor mark) |
| [`firmware/traffic_light_cycle`](firmware/traffic_light_cycle) | Sketch for the programmable LED traffic light: a cycle of red, yellow, green, off, or a held state over the serial port. Lamps switch fully on or off so they do not flicker on camera |
| [`jetson-benchmark/`](jetson-benchmark) | Onboard timing of plain and cascade detectors, with TensorRT FP16 engines, per stage and with keyframe intervals |
| [`sample-frames/`](sample-frames) | 24 testbed frames (1280 × 720) for the demo and the benchmark |

## Safety and scope

* `record.py`, `tb_camera.py`, `pilot_check.py` and `label_marks.py` never command the motors.
* `drive_record.py` drives the vehicle and reuses the lab's drive and lane code, which is **not** part of this repository. Run it only when you own that code and the track is clear.
* All camera ranges in `tb_camera.py` were read from one D435, and the linear scaling of exposure is **assumed** and tested by `record.py check`.
* The Jetson benchmark was written for an Orin Nano. It needs a rebuild for the TX2 (Python 3.6, JetPack 4.4), because Ultralytics requires Python 3.8 or newer.
