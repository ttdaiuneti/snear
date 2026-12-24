"""norounding.py on every fold and setting: main (five folds), std and luk (fold 1).   python norounding_all.py
SNEAR runs with the rounding to multiples of 2^-36 removed; the ordered reduct is compared with the recorded one.   Log: norounding_all.log"""
import json, os, sys, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import unit as U
s = open(os.path.join(HERE, "frs3.py")).read(); a = "np.round(np.where(s > 0, X / np.where(s > 0, s, 1.0), 0.0) * GRID) / GRID"; assert s.count(a) == 1
f = types.ModuleType("frs3_raw"); f.__file__ = os.path.join(HERE, "frs3.py"); sys.modules["frs3_raw"] = f; exec(compile(s.replace(a, "np.where(s > 0, X / np.where(s > 0, s, 1.0), 0.0)"), "frs3_raw", "exec"), f.__dict__); f.warm("min"); f.warm("luk")
for block, sg, tn in (("main", .25, "min"), ("std", "std", "min"), ("luk", .25, "luk")):
    rec = [r for r in map(json.loads, open(os.path.join(HERE, "..", "results", block + ".jsonl"))) if r["method"] == "SHARED"]; same = 0
    for r in sorted(rec, key=lambda r: (r["time"])):
        X, y, *_ = U.split(r["dataset"], r["fold"]); R = [int(v) for v in f.reduce("SHARED", X, y, sg, tn)]; ok = R == r["R"]; same += ok
        d = next((i for i, (p, q) in enumerate(zip(R, r["R"])) if p != q), min(len(R), len(r["R"])))
        print(block, r["dataset"], r["fold"], "same" if ok else f"DIFFERENT first at step {d + 1} of {len(r['R'])} (length {len(R)})", flush=True)
    print(f"finished {block}: same on {same} of {len(rec)}", flush=True)
