"""The assumption |z| < 2^16 of the arithmetic proposition, for every table, fold and scale parameter of the study.   python check_grid.py"""
import numpy as np, frs3 as f, unit as U
from run import MAIN, MANY
w = 0.0; nmax = 0
for s in MAIN + MANY:
    for k in range(1, 6):
        X, y, *_ = U.split(s, k); nmax = max(nmax, len(y))
        for sg in ((.25, "std") if s in MAIN and k == 1 else (.25,)): v = float(np.abs(f.scale(X, sg)).max()); w = max(w, v); assert v < 2 ** 16, (s, k, sg)
print("largest |z|", w, "(limit 65536); largest training part", nmax, "(limit 131072)")
