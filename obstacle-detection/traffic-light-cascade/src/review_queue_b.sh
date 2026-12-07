#!/bin/bash
# Second step without enlargement: build crops, train, evaluate. Logs in EffDet/results/review/
cd "/f/<ID>/5 Research Work/New Obs Detection/Revision_2026/EffDet/code"
L="../results/review"
mkdir -p "$L"
python bstld_cascade.py build 1.6 160 m1 > "$L/log_build_m1.txt" 2>&1
python train_s2_m1.py > "$L/log_train_m1.txt" 2>&1
python review_ablation.py bstld_s2m1 > "$L/log_ablation_m1.txt" 2>&1
echo queue_b_done
