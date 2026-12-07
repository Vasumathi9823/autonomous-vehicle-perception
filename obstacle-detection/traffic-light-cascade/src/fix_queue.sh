#!/bin/bash
# Lane C: first stage trained as a one class signal head localizer (single_cls=true), all other settings copied from the
# baseline of the same width (train_from_args.py). Then the cascade with the unchanged second stage bstld_s2s16, and the
# comparison on the validation drives (fix_compare_val.py). 640 first, then 1280.
cd "/f/<ID>/5 Research Work/New Obs Detection/Revision_2026/EffDet/code"
L="../results/fix"
mkdir -p "$L"
log () { echo "$(date '+%F %T') $*" >> "$L/fix_queue.txt"; }
for q in 640 1280; do
  log "start bstld_h$q"
  python train_from_args.py "bstld_n$q" "bstld_h$q" single_cls=true > "$L/log_bstld_h$q.txt" 2>&1; rc=$?
  log "end bstld_h$q exit $rc"
  if [ $rc -eq 0 ]; then
    python bstld_cascade.py eval "bstld_h$q" "$q" bstld_s2s16 "s16_h$q" 1.6 64 > "$L/eval_h$q.txt" 2>&1; rc=$?
    log "eval h$q exit $rc"
    python fix_compare_val.py > "$L/compare_val.txt" 2>&1
    log "compare done"
  fi
done
log "FIX QUEUE FINISHED"
