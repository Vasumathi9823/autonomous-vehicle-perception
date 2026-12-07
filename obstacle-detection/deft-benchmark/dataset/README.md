# DEFT dataset card

| Item | Value |
|---|---|
| Name | DEFT, Driving Environment for Fine grained Testing |
| Task | Object detection, YOLO format |
| Images | 2,768 (train 1,937, val 554, test 277) |
| Instances | 7,431 (train 5,521, val 1,278, test 632) |
| Classes | 10: `3-way-intersection`, `4-way-intersection`, `stop`, `pedestrian-crossing`, `car`, `red-light`, `green-light`, `yellow-light`, `slow`, `traffic-light` |
| Scene | One tenth scale vehicle, indoor track of about 4 × 6 m, lane markings, signs, LED traffic lights |
| Annotation | Roboflow exports, bounding boxes, with an automated repair of inconsistent traffic light labels |
| License | CC BY 4.0 (as stated in the Roboflow exports) |
| Known issue | The version 1 splits contain near duplicate frames across train and test. Test scores are optimistic, see [`../README.md`](../README.md) |

`data.yaml` has relative paths (`./train/images` and so on), so unpack the release file and point Ultralytics to it:

```bash
yolo detect val model=best.pt data=data/DEFT/data.yaml
```

`samples/` has 24 test images with their label files for a quick look. Label format: `class x_center y_center width height`, normalized to 1.
