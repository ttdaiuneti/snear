"""Does the rounding of the scaled values to multiples of 2^-36 change a reduct?   python norounding.py
SNEAR runs on the first fold of the 16 tables (main setting) once with the rounding step removed; the ordered reduct is compared with results/main.jsonl.   Log: norounding.log"""
import json, os, sys, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import unit as U
s = open(os.path.join(HERE, "frs3.py")).read(); a = "np.round(np.where(s > 0, X / np.where(s > 0, s, 1.0), 0.0) * GRID) / GRID"; assert s.count(a) == 1
f = types.ModuleType("frs3_raw"); f.__file__ = os.path.join(HERE, "frs3.py"); sys.modules["frs3_raw"] = f; exec(compile(s.replace(a, "np.where(s > 0, X / np.where(s > 0, s, 1.0), 0.0)"), "frs3_raw", "exec"), f.__dict__); f.warm("min")
ref = {r["dataset"]: r for r in map(json.loads, open(os.path.join(HERE, "..", "results", "main.jsonl"))) if r["fold"] == 1 and r["method"] == "SHARED"}; same = 0
for d in sorted(ref, key=lambda d: ref[d]["time"]):
    X, y, *_ = U.split(d, 1); Z = f.scale(X, .25); R = [int(v) for v in f.reduce("SHARED", X, y)]; ok = R == ref[d]["R"]; same += ok; print(d, "values changed by the rounding", int((Z != np.round(Z * 2.0 ** 36) / 2.0 ** 36).sum()), "of", Z.size, "same ordered reduct", ok, flush=True)
print("finished: same on", same, "of", len(ref))
