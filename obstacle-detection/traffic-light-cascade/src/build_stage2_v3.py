"""Build stage 2 training crops with a wider context (crop side = 2.5 x proposal size, at least 96 native pixels) for one fold.
Same jitter and negatives as the main study (code/cascade.py build_stage2).  usage: python build_stage2_v3.py FOLD [...]"""
import os, sys
R = r"<PROJECT_ROOT>\Revision_2026"
sys.path.insert(0, R + r"\code")
import cascade as C
C.SCALE, C.MIN_SIDE = 2.5, 96
for f in sys.argv[1:]:
    C.build_stage2(int(f), f"{R}/data/stage2v3_f{f}")
