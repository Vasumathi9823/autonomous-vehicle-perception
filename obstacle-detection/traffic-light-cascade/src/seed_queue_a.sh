#!/bin/bash
# Lane A (large runs): two more seeds of the BSTLD baselines at 1280 and 960 pixels.
cd "/f/<ID>/5 Research Work/New Obs Detection/Revision_2026/EffDet/code"
L="../results/seeds"; mkdir -p "$L"
for job in "bstld_n1280 bstld_n1280_seed1 seed=1" "bstld_n1280 bstld_n1280_seed2 seed=2" \
           "bstld_n960 bstld_n960_seed1 seed=1" "bstld_n960 bstld_n960_seed2 seed=2"; do
  set -- $job
  echo "$(date '+%F %T') start $2" >> "$L/queue_a.txt"
  python train_from_args.py "$@" > "$L/log_$2.txt" 2>&1; rc=$?
  echo "$(date '+%F %T') end $2 exit $rc" >> "$L/queue_a.txt"
done
echo "$(date '+%F %T') LANE A FINISHED" >> "$L/queue_a.txt"
