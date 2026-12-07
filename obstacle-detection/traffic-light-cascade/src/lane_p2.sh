#!/bin/bash
# BSTLD baseline with a stride 4 (P2) detection level at 1280 pixels. All settings copied from bstld_n1280, only the
# network changes (code/models/yolo11n-p2.yaml, COCO weights of YOLO11n transferred where the layers match).
cd "/f/<ID>/5 Research Work/New Obs Detection/Revision_2026/EffDet/code"
L="../results/next"; R="<PROJECT_ROOT>/Revision_2026"
log () { echo "$(date '+%F %T') $*" >> "$L/queue_next.txt"; }
log "start bstld_p2_1280"
python train_from_args.py bstld_n1280 bstld_p2_1280 model=code/models/yolo11n-p2.yaml "pretrained=$R/yolo11n.pt" > "$L/log_bstld_p2_1280.txt" 2>&1; rc=$?
log "end bstld_p2_1280 exit $rc"
