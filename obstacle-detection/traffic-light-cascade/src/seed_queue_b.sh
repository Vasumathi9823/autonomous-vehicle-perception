#!/bin/bash
# Lane B (smaller runs): two more seeds of the BSTLD second stage and the 640 pixel baseline,
# then BDD100K retrained on the schedule the paper states (100 epochs baseline, 50 epochs second stage).
cd "/f/<ID>/5 Research Work/New Obs Detection/Revision_2026/EffDet/code"
L="../results/seeds"; mkdir -p "$L"
for job in "bstld_s2s16 bstld_s2s16_seed1 seed=1" "bstld_s2s16 bstld_s2s16_seed2 seed=2" \
           "bstld_n640 bstld_n640_seed1 seed=1" "bstld_n640 bstld_n640_seed2 seed=2" \
           "bdd_y11n_640 bdd_y11n_640_e100 epochs=100" "bdd_s2 bdd_s2_e50 epochs=50"; do
  set -- $job
  echo "$(date '+%F %T') start $2" >> "$L/queue_b.txt"
  python train_from_args.py "$@" > "$L/log_$2.txt" 2>&1; rc=$?
  echo "$(date '+%F %T') end $2 exit $rc" >> "$L/queue_b.txt"
done
echo "$(date '+%F %T') LANE B FINISHED" >> "$L/queue_b.txt"
