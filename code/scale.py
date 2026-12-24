"""Running time against the number of objects: SNEAR and FA-FPR+ on stratified random subsets of the training part of fold 1.   python scale.py
FRS-min, sigma 0.25, alpha 1. Three draws for each size below the full training part; the two methods run one after the other on the same subset, one thread."""
import json, os, time, numpy as np, frs3 as f, unit as U
if __name__ == "__main__":
    f.warm(); h = open(os.path.join(U.HERE, "..", "results", "scale.jsonl"), "w")
    for d in ("hls4ml-jets", "numerai28-6", "miniboone", "jannis", "vehicle-sensit"):
        X, y, *_ = U.split(d, 1); n = len(y)
        for q in (5000, 10000, 20000, 40000, n):
            for s in range(1 if q == n else 3):
                r = np.random.default_rng(s); i = np.arange(n) if q == n else np.sort(np.concatenate([r.choice(np.flatnonzero(y == c), max(1, round(q * (y == c).mean())), replace=False) for c in np.unique(y)])); t = {}; R = {}
                for m in ("SHARED", "SCAN"): c = time.perf_counter(); R[m] = f.reduce(m, X[i], y[i]); t[m] = time.perf_counter() - c
                assert R["SHARED"] == R["SCAN"]; k = dict(dataset=d, n=len(i), full=q == n, draw=s, shared=t["SHARED"], scan=t["SCAN"], size=len(R["SCAN"]), load=os.getloadavg()[0]); h.write(json.dumps(k) + "\n"); h.flush(); print(d, len(i), s, f"{t['SHARED']:.3f} {t['SCAN']:.3f} ratio {t['SCAN'] / t['SHARED']:.2f} |R| {len(R['SCAN'])} load {k['load']:.2f}", flush=True)
