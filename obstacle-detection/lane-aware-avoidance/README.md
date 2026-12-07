# Lane Aware Obstacle Detection and Avoidance

A vehicle in the next lane is harmless, a vehicle in the own lane is not. This project turns a detection into a decision on the one tenth scale vehicle.

## Pipeline

| Step | What happens |
|---|---|
| 1. Camera | Stereo camera on the vehicle |
| 2. Detect | YOLOv8n fine tuned on DEFT car images finds the obstacle vehicle |
| 3. In our lane? | Lane lines come from HSV color segmentation of the bottom half of the image, fitted with two polynomial curves. The box center must lie between the left and right line |
| 4. Room to pass? | Clearance = (lane width − obstacle width) / 2 − 0.05 m. **PASS** if the clearance is above 0, otherwise **HALT**. Obstacles outside the lane are ignored |

## Why a detector alone is not enough

As reported on the project slides:

* A YOLOv8n trained on BDD100K scored 0.685 on its own data but 0.045 on the testbed: the obstacle car is small, nearly square and indoors, unlike any car in the training set.
* Without the lane check, the vehicle halted unnecessarily in 54 % of the cases, which makes it unusable in traffic.

These numbers are quoted from the slides and were not re-derived for this repository.

## Contents

| Path | Content |
|---|---|
| [`slides/`](slides) | The demo and the technical presentation (`.pptx`), a PDF of the demo slides and slide images |
| [`notebooks/obstacle_detection_updates.ipynb`](notebooks/obstacle_detection_updates.ipynb) | Detection, lane fitting and the pass or halt rule. Roboflow key removed, set `ROBOFLOW_API_KEY` in the environment |

<p align="center">
  <img src="slides/png/s-1.png" width="46%" alt="Title slide">
  <img src="slides/png/s-4.png" width="46%" alt="What we did: camera, detect, in our lane, room to pass">
</p>
