"""Stage 2 training crops on the audited DEFT-v3 labels.  usage: python build_stage2_v4.py SCALE MIN_SIDE TAG FOLD [FOLD ...]
e.g.  python build_stage2_v4.py 1.6 64 s16 0 1 2 3 4   -> data/stage2v4s16_f<k>"""
import os, sys
R = r"<PROJECT_ROOT>\Revision_2026"
sys.path.insert(0, R + r"\code")
import cascade as C
C.D = R + r"\data\deft_v3"
C.SCALE, C.MIN_SIDE = float(sys.argv[1]), int(sys.argv[2])
for f in sys.argv[4:]:
    C.build_stage2(int(f), f"{R}/data/stage2v4{sys.argv[3]}_f{f}")
