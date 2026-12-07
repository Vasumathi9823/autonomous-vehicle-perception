#!/bin/bash
# Test evaluation of the stride 4 (P2 head) YOLO11n trained at 1280 (runs/bstld_p2_1280, one run, seed 0), with the paper protocol.
# 1. full frame predictions on test and val (bstld_predict.py, as for the plain baselines)
# 2. the same P2 detector as the first stage of the cascade, with the unchanged second stage bstld_s2s16 (beta chosen on val)
# Inference only, no training.
cd "/f/<ID>/5 Research Work/New Obs Detection/Revision_2026/EffDet/code"
L="../results/next"
log () { echo "$(date '+%F %T') $*" >> "$L/queue_next.txt"; }
log "P2 eval: predict test"
python bstld_predict.py p2_1280 bstld_p2_1280 1280 test > "$L/eval_p2_1280.txt" 2>&1; log "P2 predict test exit $?"
python bstld_predict.py p2_1280 bstld_p2_1280 1280 val >> "$L/eval_p2_1280.txt" 2>&1; log "P2 predict val exit $?"
python bstld_cascade.py eval bstld_p2_1280 1280 bstld_s2s16 s16_p2_1280 1.6 64 >> "$L/eval_p2_1280.txt" 2>&1; log "P2 cascade eval exit $?"
log "P2 EVAL FINISHED"
