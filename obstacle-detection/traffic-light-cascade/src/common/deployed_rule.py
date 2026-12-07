"""Offline replica of the traffic-light decision that is actually implemented in the Jetson script
lane_detection/Yolo_based_traffic_light/Slope_based_traffic_Yolov11.py:
    per-class confidence thresholds: red 0.01, yellow 0.05, green 0.50 (stop sign 0.60, not used here);
    the vehicle stops when a red or a yellow light is detected above its threshold and goes otherwise (default go).
Applied to the pooled out-of-fold detections of the corrected frames that contain exactly one LED state.
Writes results/deployed_rule.json (Wilson 95% intervals)."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from decision_analysis import frame_states, wilson

R = r"<PROJECT_ROOT>\Revision_2026"
TH = {5: 0.01, 7: 0.05}          # red, yellow trigger a stop


def stops(pc, pf):
    return bool(((pc == 5) & (pf >= TH[5])).any() or ((pc == 7) & (pf >= TH[7])).any())


out = {}
for tag in ('v2base', 'v2bddinit', 'v2res960', 'v2cascade'):
    fs = [(cl[0], pc, pf) for cl, pc, pf in frame_states(tag) if len(cl) == 1]
    red = [stops(pc, pf) for c, pc, pf in fs if c == 5]
    yel = [stops(pc, pf) for c, pc, pf in fs if c == 7]
    grn = [stops(pc, pf) for c, pc, pf in fs if c == 6]
    out[tag] = {'n_red': len(red), 'n_yellow': len(yel), 'n_green': len(grn),
                'false_go_on_red': wilson(sum(1 for s in red if not s), len(red)),
                'false_go_on_yellow': wilson(sum(1 for s in yel if not s), len(yel)),
                'false_stop_on_green': wilson(sum(1 for s in grn if s), len(grn))}
    r = out[tag]
    print(f"{tag:10s} false-go red {100*r['false_go_on_red'][0]:.1f} [{100*r['false_go_on_red'][1]:.1f},{100*r['false_go_on_red'][2]:.1f}]"
          f" | false-go yellow {100*r['false_go_on_yellow'][0]:.1f} | false-stop green {100*r['false_stop_on_green'][0]:.1f} [{100*r['false_stop_on_green'][1]:.1f},{100*r['false_stop_on_green'][2]:.1f}]")
json.dump(out, open(f"{R}/results/deployed_rule.json", 'w'), indent=1)
