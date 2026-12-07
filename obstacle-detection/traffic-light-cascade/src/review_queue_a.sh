#!/bin/bash
# Overnight inference queue for the review analyses (BSTLD test video). Logs in EffDet/results/review/
cd "/f/<ID>/5 Research Work/New Obs Detection/Revision_2026/EffDet/code"
L="../results/review"
mkdir -p "$L"
python review_temporal.py bstld_n960 bstld_n1280 > "$L/log_temporal.txt" 2>&1
python review_ablation.py > "$L/log_ablation.txt" 2>&1
python review_sahi.py > "$L/log_sahi.txt" 2>&1
python review_degrade.py > "$L/log_degrade.txt" 2>&1
echo queue_a_done
