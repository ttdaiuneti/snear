"""Hashes for the measurements outside run.py (repeat, small, scale2, full, pairs): code, data and the full-size arrays.   FULL_DATA=... python extra_manifest.py
Output: ../results/extra.manifest.json"""
import hashlib, json, os, platform
from importlib.metadata import version
import numpy as np
from fetch_data import sha, LARGE, MANY
H = os.path.dirname(os.path.abspath(__file__)); h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); F = os.environ["FULL_DATA"]
full = {}
for s in ("creditcard", "miniboone", "hls4ml-jets"):
    with np.load(os.path.join(F, s + ".npz")) as z: full[s] = dict(openml=LARGE[s], sha256_arrays=sha(z["X"], z["y"]), n=len(z["y"]), m=z["X"].shape[1])
json.dump(dict(code={f: h(os.path.join(H, f)) for f in ("frs3.py", "unit.py", "scans.py", "scans4.py", "repeat.py", "small.py", "scale.py", "scale2.py", "full.py", "pairs.py", "factors.py", "fetch_data.py")},
               results={f: h(os.path.join(H, "..", "results", f + ".jsonl")) for f in ("repeat", "small", "scale", "scale2", "full", "pairs", "factors")}, data={s: h(os.path.join(H, "..", "data", s + ".npz")) for s in (*LARGE, *MANY)},
               full_size_data=full, python=platform.python_version(), system=platform.platform(), packages={p: version(p) for p in ("numpy", "numba", "scikit-learn", "pandas")}), open(os.path.join(H, "..", "results", "extra.manifest.json"), "w"), indent=1)
