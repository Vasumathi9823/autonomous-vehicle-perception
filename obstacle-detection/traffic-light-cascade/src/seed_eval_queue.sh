#!/bin/bash
# Evaluates each seed as soon as its training runs have finished (waits on the lines of queue_a.txt / queue_b.txt),
# then BDD100K with the full length runs, then the seed summary. Inference only.
cd "/f/<ID>/5 Research Work/New Obs Detection/Revision_2026/EffDet/code"
L="../results/seeds"
wait_run () {  # wait until the training of run $1 has ended; return 1 if it failed
  until grep -q "end $1 exit" "$L"/queue_*.txt 2>/dev/null; do sleep 300; done
  grep -q "end $1 exit 0" "$L"/queue_*.txt
}
log () { echo "$(date '+%F %T') $*" >> "$L/eval_queue.txt"; }
for job in "1280 1" "1280 2" "640 1" "640 2" "960 1" "960 2"; do
  set -- $job; q=$1; k=$2
  if wait_run "bstld_n${q}_seed${k}" && wait_run "bstld_s2s16_seed${k}"; then
    log "eval $q seed $k"
    python bstld_predict.py "n${q}_seed${k}" "bstld_n${q}_seed${k}" "$q" test > "$L/eval_n${q}_seed${k}.txt" 2>&1
    python bstld_cascade.py eval "bstld_n${q}_seed${k}" "$q" "bstld_s2s16_seed${k}" "s16_n${q}_seed${k}" 1.6 64 >> "$L/eval_n${q}_seed${k}.txt" 2>&1
    log "done $q seed $k exit $?"
    python seed_summary.py > "$L/seed_summary.txt" 2>&1
  else
    log "skip $q seed $k, a training run failed"
  fi
done
if wait_run bdd_y11n_640_e100 && wait_run bdd_s2_e50; then
  log "eval BDD100K full length"
  cd ../../code
  BDD_S1=bdd_y11n_640_e100 BDD_S2=bdd_s2_e50 BDD_SUFFIX=_e100 python cascade_bdd.py eval > "../EffDet/results/seeds/eval_bdd_e100.txt" 2>&1
  BDD_SUFFIX=_e100 python bdd_bootstrap.py >> "../EffDet/results/seeds/eval_bdd_e100.txt" 2>&1
  cd ../EffDet/code
  log "done BDD100K exit $?"
fi
log "EVAL QUEUE FINISHED"
