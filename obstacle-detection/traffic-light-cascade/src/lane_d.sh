#!/bin/bash
# Lane D: reruns from scratch, with unchanged settings, of the two trainings that crashed on 28 Nov
# (bstld_h640 at epoch 45, 12:16, and bstld_n960_seed2 at epoch 39, 12:27; the driver logged a GPU error
# while three trainings shared the GPU). The crashed runs are kept as runs/*_crashed_ep*.
# Starts only when lane B or lane C has finished, so that at most two trainings share the GPU.
cd "/f/<ID>/5 Research Work/New Obs Detection/Revision_2026/EffDet/code"
LS="../results/seeds"; LF="../results/fix"
log () { echo "$(date '+%F %T') $*" >> "$LS/queue_d.txt"; }
log "lane D waiting for lane B or lane C"
until grep -q "LANE B FINISHED" "$LS/queue_b.txt" 2>/dev/null || grep -q "FIX QUEUE FINISHED" "$LF/fix_queue.txt" 2>/dev/null; do sleep 300; done

log "start bstld_h640 (rerun)"
python train_from_args.py bstld_n640 bstld_h640 single_cls=true > "$LF/log_bstld_h640.txt" 2>&1; rc=$?
log "end bstld_h640 exit $rc"
if [ $rc -eq 0 ]; then
  python bstld_cascade.py eval bstld_h640 640 bstld_s2s16 s16_h640 1.6 64 > "$LF/eval_h640.txt" 2>&1
  log "eval h640 exit $?"
  python fix_compare_val.py > "$LF/compare_val.txt" 2>&1
  log "compare done"
fi

log "start bstld_n960_seed2 (rerun)"
python train_from_args.py bstld_n960 bstld_n960_seed2 seed=2 > "$LS/log_bstld_n960_seed2.txt" 2>&1; rc=$?
log "end bstld_n960_seed2 exit $rc"
if [ $rc -eq 0 ]; then
  python bstld_predict.py n960_seed2 bstld_n960_seed2 960 test > "$LS/eval_n960_seed2.txt" 2>&1
  python bstld_cascade.py eval bstld_n960_seed2 960 bstld_s2s16_seed2 s16_n960_seed2 1.6 64 >> "$LS/eval_n960_seed2.txt" 2>&1
  log "eval 960 seed 2 exit $?"
  python seed_summary.py > "$LS/seed_summary.txt" 2>&1
fi
log "LANE D FINISHED"
