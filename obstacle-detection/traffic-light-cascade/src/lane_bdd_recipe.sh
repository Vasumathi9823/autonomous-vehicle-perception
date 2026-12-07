#!/bin/bash
# BDD100K with exactly the BSTLD protocol (see bdd_recipe.py). Step 1: K = 20 with the existing second stage (inference only).
# Step 2: crops with the BSTLD recipe, second stage retrained for 50 epochs (settings of bdd_s2_e50, only the data differ),
# then K = 20 with the new second stage, then the paired bootstrap for both.
cd "/f/<ID>/5 Research Work/New Obs Detection/Revision_2026/EffDet/code"
L="../results/next"; mkdir -p "$L"
log () { echo "$(date '+%F %T') $*" >> "$L/queue_next.txt"; }
log "bdd K20 eval with existing second stage"
python bdd_recipe.py eval bdd_s2_e50 _e100_k20 > "$L/eval_bdd_k20.txt" 2>&1; log "bdd K20 eval exit $?"
(cd ../../code && BDD_SUFFIX=_e100_k20 python bdd_bootstrap.py >> "../EffDet/results/next/eval_bdd_k20.txt" 2>&1); log "bdd K20 bootstrap exit $?"
log "build BDD crops with the BSTLD recipe"
python bdd_recipe.py build > "$L/log_build_bdd_r4.txt" 2>&1; rc=$?; log "build exit $rc"
[ $rc -eq 0 ] || exit 1
log "start bdd_s2r4_e50"
python train_from_args.py bdd_s2_e50 bdd_s2r4_e50 "data=<PROJECT_ROOT>/Revision_2026/data/stage2_bdd_r4/stage2.yaml" > "$L/log_bdd_s2r4_e50.txt" 2>&1; rc=$?
log "end bdd_s2r4_e50 exit $rc"
[ $rc -eq 0 ] || exit 1
python bdd_recipe.py eval bdd_s2r4_e50 _r4_k20 > "$L/eval_bdd_r4_k20.txt" 2>&1; log "bdd r4 K20 eval exit $?"
(cd ../../code && BDD_SUFFIX=_r4_k20 python bdd_bootstrap.py >> "../EffDet/results/next/eval_bdd_r4_k20.txt" 2>&1); log "bdd r4 K20 bootstrap exit $?"
log "BDD RECIPE LANE FINISHED"
