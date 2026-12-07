# Script index

Generated from the first documentation line of each script. `common/` holds helper modules shared with the analysis scripts.

| Script | What it does |
|---|---|
| `all_misses.py` | Montage of missed or badly localised LEDs of one fold for the cascade system, to see what the failures look like. |
| `ap_vs_iou.py` | LED AP at several IoU thresholds (0.2 to 0.7) for cached systems, audited labels.  usage: python ap_vs_iou.py TAG [TAG ...] |
| `bdd_recipe.py` | BDD100K with exactly the BSTLD protocol of the paper. |
| `bstld_cascade.py` | Coarse to fine two stage detector on BSTLD (native frames 1280 x 720). |
| `bstld_predict.py` | Cache and score full frame predictions of a plain detector on BSTLD (val or official test). |
| `bstld_size_bins.py` | Size specific AP on the BSTLD official test video for the plain detectors and the cascade (uses cached predictions, CPU only). |
| `bstld_size_bins_all.py` | Size specific AP on the BSTLD official test video for the plain detectors and the cascade (uses cached predictions, CPU only). |
| `bstld_temporal.py` | Carry boxes between frames: stage 1 only on every N th frame of a video, stage 2 on every frame. |
| `bstld_union.py` | Does keeping the stage 1 detections next to the cascade detections help (large and medium lights, fewer lost)? |
| `build_bstld.py` | Convert the Bosch Small Traffic Lights Dataset (BSTLD) to YOLO format with hard links (no copy of the PNG files). |
| `build_deft_v3.py` | DEFT-v3 = DEFT-v2 minus LED boxes that were found, by visual inspection, not to contain an LED (second label audit). |
| `build_stage2_v3.py` | Build stage 2 training crops with a wider context (crop side = 2.5 x proposal size, at least 96 native pixels) for one fold. |
| `build_stage2_v4.py` | Stage 2 training crops on the audited DEFT-v3 labels.  usage: python build_stage2_v4.py SCALE MIN_SIDE TAG FOLD [FOLD ...] |
| `cascade_eval_fold.py` | Evaluate the coarse to fine two stage detector for one fold with a given stage 1 and stage 2 run.  beta is chosen on the VALIDATION fold. |
| `cascade_variants.py` | Inference-only variants of the coarse to fine two stage detector (no new training), tuned on the VALIDATION fold only. |
| `cross_ci.py` | Two level bootstrap (150 frame blocks of the test video + training runs, 2,000 resamples) for comparisons between systems: |
| `d80_ci.py` | Confidence interval for the gain in recognition distance that covers both the test frames and the training runs. |
| `delay_v4.py` | Delay of the first recognition of lights that enter the view (review_stats.delay), with thresholds selected on the validation drives. |
| `demo_cascade.py` | Standalone demo of the two stage cascade: reads a folder of frames and writes an annotated GIF. |
| `diag_small_val.py` | Why does the cascade miss small lamps?  Validation drives only (no test frames), CPU only, from the cached predictions. |
| `error_attr_v3.py` | Where is the LED accuracy lost, on the audited labels (DEFT-v3) and the retrained systems? |
| `eval_audit_e150.py` | Label audit at 150 epochs: score the detector trained on the ORIGINAL labels (fold k) against the audited DEFT-v3 labels |
| `extract_bstld.py` | Extract the Bosch Small Traffic Lights archives into their own empty folders (zipfile refuses path traversal). |
| `fair_loc_cls.py` | Check of two claims, BSTLD test video, thresholds from the validation drives, mean of three runs. Cached predictions only. |
| `fair_loc_cls2.py` | Follow up of fair_loc_cls.py. |
| `fast_cascade.py` | GPU resident coarse to fine two stage detector for low latency. |
| `finish_run.py` | Complete the post-training step of code/run_exp.py for a run whose training finished but whose final validation was interrupted (power cut). |
| `fix_compare_val.py` | Cascade with the state detector as first stage (n) against the cascade with a one class signal head localizer as first stage (h), |
| `fix_queue.sh` | Lane C: first stage trained as a one class signal head localizer (single_cls=true), all other settings copied from the |
| `fold_failures.py` | Montage of missed or badly localised LEDs of one fold for the cascade system, to see what the failures look like. |
| `frontier.py` | Pooled out-of-fold comparison of detector systems (accuracy side of the accuracy versus compute plot). |
| `get_bstld.sh` | Bosch Small Traffic Lights Dataset (non-commercial research licence), Zenodo record 12706046. Resumable. |
| `jetson_bench.py` | Latency benchmark for traffic light detectors on an embedded GPU (written for the Jetson Orin Nano, runs on any CUDA machine). |
| `lane_bdd_recipe.sh` | BDD100K with exactly the BSTLD protocol (see bdd_recipe.py). Step 1: K = 20 with the existing second stage (inference only). |
| `lane_d.sh` | Lane D: reruns from scratch, with unchanged settings, of the two trainings that crashed on 28 Nov |
| `lane_p2.sh` | BSTLD baseline with a stride 4 (P2) detection level at 1280 pixels. All settings copied from bstld_n1280, only the |
| `lane_p2_eval.sh` | Test evaluation of the stride 4 (P2 head) YOLO11n trained at 1280 (runs/bstld_p2_1280, one run, seed 0), with the paper protocol. |
| `loc_analysis.py` | For every ground truth LED that is found with the right class but IoU < 0.5, show how the box differs (signed pixel offsets, size ratio). |
| `loc_analysis2.py` | Box bias and spread of the cascade against the audited ground truth, plus a label noise simulation. |
| `loc_failures.py` | Montage of missed or badly localised LEDs of one fold for the cascade system, to see what the failures look like. |
| `make_jobs_e150.py` | Queue every plain detector at 150 epochs on all five folds. |
| `make_jobs_v3.py` | (Re)generate the DEFT benchmark queue so that EVERY system is trained on the audited labels (deft_v3) on ALL five grouped folds. |
| `map_ci_fix.py` | mAP intervals with states that have no ground truth in a resample left out (as the evaluator does with nanmean). |
| `model_agreement.py` | Are the box errors label noise or model variance?  Compare two independently trained cascades with each other and with the ground truth. |
| `p2_compare.py` | Stride 4 (P2 head) YOLO11n at 1280 against the plain detector and the cascade, on the BSTLD test video. |
| `predict_fold.py` | Cache full frame test predictions of a plain detector for one fold of the corrected DEFT-v2 data. |
| `recall48_ci.py` | Same two level bootstrap as d80_ci.py (150 frame blocks + training runs, 2,000 resamples) for the recall gain at precision 0.9 |
| `review_ablation.py` | Where does the gain of the second step come from.  BSTLD test video, proposals of the 1280 pixel first step (cached), second step bstld_s2s16. |
| `review_ablation_matched.py` | Ablation results at the matched operating point (pooled precision 0.9 over the three states), from the saved predictions of |
| `review_common.py` | Shared helpers for the analyses that answer the review of the paper draft (BSTLD official test video). |
| `review_degrade.py` | Image degradations on the BSTLD test video (every 2nd frame, 4,167 frames): how do the pixel requirements and the gain of the two step |
| `review_degrade_matched.py` | Degradation results at the matched operating point (pooled precision 0.9 over the three states, per system and condition), |
| `review_matched.py` | Read fraction per lamp diameter at a matched operating point. |
| `review_queue_a.sh` | Overnight inference queue for the review analyses (BSTLD test video). Logs in EffDet/results/review/ |
| `review_queue_b.sh` | Second step without enlargement: build crops, train, evaluate. Logs in EffDet/results/review/ |
| `review_s960_cascade.py` | Two step scheme on top of a larger first step network: YOLO11s at 960 pixels (runs/bstld_s960) as the first step, with the second step |
| `review_sahi.py` | Sliced inference (Akyon et al., SAHI) with the whole frame detector of 640 pixels on the BSTLD test video. |
| `review_stats.py` | Statistics for the review answers, CPU only, from saved predictions. |
| `review_temporal.py` | Following lights across frames on the BSTLD test video: fixed key frame interval N and an adaptive interval. |
| `run_casc_t640.py` | Inference only: coarse to fine detector whose 640 pixel first stage is the 150 epoch nano detector, so that the first stage |
| `run_casc_t640_variants.py` | Inference only: second stage variants (96 and 128 pixel crops, BDD100K crop initialisation) behind the SAME first stage as |
| `run_proposal_ablation.py` | Inference only: is the housing class the reason a small first stage works?  Same weights as v3cascade_t320 and v3cascade_t640, |
| `run_s1_small_evals.py` | Inference only: how small can the first stage input be?  Existing weights (stage 1 trained at 640 pixels, 60 epochs), no training. |
| `run_s1n960_evals.py` | Inference only: coarse to fine detector with a 960 pixel first stage, using existing weights (no training). |
| `seed_eval_queue.sh` | Evaluates each seed as soon as its training runs have finished (waits on the lines of queue_a.txt / queue_b.txt), |
| `seed_queue_a.sh` | Lane A (large runs): two more seeds of the BSTLD baselines at 1280 and 960 pixels. |
| `seed_queue_b.sh` | Lane B (smaller runs): two more seeds of the BSTLD second stage and the 640 pixel baseline, |
| `seed_summary.py` | Training seed variation on the BSTLD test video. |
| `size_ap.py` | AP at IoU 0.5 per lamp size bin (threshold free), plain detector against cascade, on BSTLD (3 runs per width) and BDD100K. |
| `size_bins.py` | AP at IoU 0.5 inside object size bins (COCO style ignore rules), so that a result can be compared with published size specific numbers. |
| `size_law.py` | Does detectability depend on the apparent size of the LED at the network input? |
| `size_rule_bstld.py` | CPU only, reads cached predictions. BSTLD official test: how many pixels does FINDING a light need and how many does READING its state need. |
| `sliced_infer.py` | Sliced inference as in SAHI (Akyon et al., arXiv 2202.06934), applied to the plain YOLO11n baseline of one fold, as a literature benchmark. |
| `sliced_infer_v3.py` | Sliced inference as in SAHI (Akyon et al., arXiv 2202.06934), applied to the plain YOLO11n baseline of one fold, as a literature benchmark. |
| `start_bstld_after_A.py` | (no description) |
| `start_nano_after_bstld.py` | (no description) |
| `train_bstld_s960.py` | Larger single scale baseline on BSTLD: YOLO11s at 960 pixels, same settings as runs/bstld_n960 (100 epochs, batch 8, nbs 64, seed 0). |
| `train_from_args.py` | Retrain a finished run with exactly its own settings, changing only what is given on the command line. |
| `train_nwd.py` | Train with the box loss of Ultralytics modified by a Normalized Gaussian Wasserstein Distance term (Wang et al., arXiv 2110.13389). |
| `train_s2_m1.py` | Second step trained without enlargement: crops of side max(1.6 h, 160) native pixels (magnification at most 1), otherwise identical to |
| `v4_numbers.py` | All numbers that are new or revised in Paper_SMC/main_v4.tex (BSTLD test video and BDD100K test images). |
| `valthr_cross.py` | Operating point from the VALIDATION drives (as valthr_eval3.py), cascades at 640 and 960 against the plain detector at 1280. |
| `valthr_eval.py` | Operating point set on the VALIDATION drives, applied unchanged to the test video. |
| `valthr_eval3.py` | valthr_eval.py for all three training runs: operating point set on the VALIDATION drives, applied unchanged to the test video. |
| `watch_queue.py` | Exit (and so report) when something needs attention in queue_nano: |
| `worker_gen.py` | File-based job queue worker (restart-safe). Jobs: Revision_2026/<queue dir>/NNN_name.job (queue dir = second argument) (one shell command per file). |
| `worker_nano.py` | File-based job queue worker (restart-safe). Jobs: Revision_2026/queue/NNN_name.job (one shell command per file). |
| `common/analysis_labels.py` | Label statistics on the original DEFT annotations (unique source frames only). |
| `common/analysis_v2.py` | Analyses on pooled out-of-fold predictions of the corrected DEFT-v2 data (CPU only). |
| `common/ap_eval.py` | Stand-alone COCO-style detection evaluation (AP at IoU thresholds) so that arbitrary pipelines (cascades) can be |
| `common/audit_eval.py` | How well did the learned out-of-fold audit (run on the ORIGINAL merged labels, without any provenance knowledge) find the |
| `common/audit_global.py` | Dataset-wide label audit with out-of-fold detectors (Phase 1: descriptive). |
| `common/audit_sheet.py` | Contact sheet of audit flags (top-confidence examples of a given type) for visual verification. |
| `common/bdd_bootstrap.py` | Paired image-level bootstrap for the BDD100K traffic-light test split (plain detector vs cascade). Writes results/bdd_bootstrap.json. |
| `common/build_bdd_tl.py` | Build a public-dataset traffic-light-STATE benchmark from BDD100K (red / green / yellow). |
| `common/build_clean_deft.py` | Build a leakage-free, group-wise 5-fold version of the DEFT dataset. |
| `common/build_deft_v2.py` | DEFT-v2: provenance-corrected labels. |
| `common/build_numbers_tables.py` | Generate manuscript/numbers.tex (numeric macros) and manuscript/tables/*_body.tex from the result files. |
| `common/build_vt.py` | Build VT_updated/Manuscript_VT_updated.tex from the submitted file (Downloads/main (2).tex). |
| `common/cascade.py` | Proposal-refinement cascade for tiny traffic-light states. |
| `common/cascade_bdd.py` | Public real-world check of the proposal-refinement cascade on BDD100K traffic-light STATES (red / green / yellow). |
| `common/collect_results.py` | Aggregate result JSONs: mean +- std over folds, paired differences vs a reference configuration. |
| `common/debug_eval_gap.py` | Why does my evaluator read lower than model.val() for LED classes?  Compare variants on fold 0. |
| `common/debug_eval_gap2.py` | Capture the validator's own post-NMS predictions and compare them with predict_cache predictions image by image. |
| `common/debug_eval_gap3.py` | Compare TP bookkeeping of the validator with my matcher for the green class on fold 0. |
| `common/decision_analysis.py` | Frame-level decision errors implied by the detector output, with Wilson 95% intervals. |
| `common/deployed_rule.py` | Offline replica of the traffic-light decision that is actually implemented in the Jetson script |
| `common/error_attribution.py` | Where is the LED accuracy lost?  For every ground-truth LED of the 1,516 out-of-fold frames, classify the outcome of a system. |
| `common/eval_cascade.py` | Score plain detector vs cascade on the held-out test fold(s) with ONE evaluator (ap_eval). |
| `common/eval_sweep.py` | Evaluate one trained model on a test set at several inference resolutions (controlled object-size sweep). |
| `common/eval_systems.py` | Cache full-frame test predictions of every compared system with ONE inference code path (predict_cache) on the corrected |
| `common/eval_v1_on_v2.py` | (no description) |
| `common/fig_size_distribution.py` | Empirical object-size comparison: DEFT LED states vs BDD100K traffic-light states at a 640-pixel detector input. |
| `common/fig_size_distribution_v2.py` | Empirical object-size comparison: DEFT LED states vs BDD100K traffic-light states at a 640-pixel detector input. |
| `common/fix_jsd_fig.py` | Make a corrected copy of the submitted Fig_area_distribution_jsd.png for the VT version. |
| `common/key_numbers.py` | Print the numbers quoted in the manuscript from the result files (single source of truth check). |
| `common/label_audit.py` | Cross-fitted, confidence-calibrated label audit of the TRAINING annotations (learned, no hand-tuned rules). |
| `common/leakage_stats.py` | Exact leakage and label-change statistics (original merged splits vs. leakage-free corrected folds). |
| `common/make_audit_lists.py` | Create list files / yamls for the leave-two-folds-out audit models M_{a,a+2} (a = 0..4). |
| `common/make_figures.py` | Figures for the manuscript: cascade schematic and the remedy comparison (reads results/pooled_eval.json). |
| `common/make_jobs.py` | (no description) |
| `common/make_jobs_v2.py` | (no description) |
| `common/make_leaky_subsets.py` | (no description) |
| `common/make_variants.py` | Training-label variants (validation/test labels are NEVER modified). |
| `common/orphan_sheet.py` | Contact sheet of orphan LED annotations (LED box centre not inside any traffic-light housing box). |
| `common/pooled_eval.py` | Pooled out-of-fold evaluation of every system with a cluster (source-group) bootstrap. |
| `common/predict_cache.py` | Inference identical to the Ultralytics validator (fp16, min-rect letterbox, multi-label NMS) but returning raw detections, |
| `common/run_exp.py` | Train one detector configuration on one DEFT fold and evaluate on the held-out test list. |
| `common/size_analysis.py` | Localisation / detection behaviour as a function of object size (empirical test of the 'scale-independent absolute |
| `common/summarize_old_runs.py` | (no description) |
| `common/topk_latency.py` | (1) Accuracy of the cascade versus the number of stage-2 proposals K (beta fixed to the value chosen on the validation fold). |
| `common/trace_class_mapping.py` | Trace how raw Roboflow class names were mapped into the merged DEFT_OD_Dataset_05_03 labels (same file name). |
| `common/trace_class_mapping2.py` | For project deft-object-detection: for every RAW box, which merged class (if any) does the same box carry? |
| `common/wait_for.py` | (no description) |
| `common/worker.py` | File-based job queue worker (restart-safe). Jobs: Revision_2026/queue/NNN_name.job (one shell command per file). |
| `common/zs_eval.py` | Zero-shot (ZS) re-evaluation of the 16 original source checkpoints on the corrected, leakage-free DEFT-v2 frames. |
