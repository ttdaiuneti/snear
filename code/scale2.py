"""scale.py for the other six tables with at least 10^4 objects: stratified random subsets of the training part of fold 1, three draws for each size, and three runs on the full
training part. The two methods run one after the other on the same subset, in alternating order.   python scale2.py      Output: ../results/scale2.jsonl"""
import json, os, time, numpy as np, frs3 as f, unit as U
if __name__ == "__main__":
    f.warm(); h = open(os.path.join(U.HERE, "..", "results", "scale2.jsonl"), "w"); k = 0
    for d in ("electrical-grid-stability", "gas-drift", "eeg-eye-state", "house-16h", "internet-firewall", "creditcard"):
        X, y, *_ = U.split(d, 1); n = len(y)
        for q in [v for v in (2500, 5000, 10000, 20000, 40000) if v < n] + [n]:
            for s in range(3):
                r = np.random.default_rng(s); i = np.arange(n) if q == n else np.sort(np.concatenate([r.choice(np.flatnonzero(y == c), max(1, round(q * (y == c).mean())), replace=False) for c in np.unique(y)])); t = {}; R = {}; k += 1
                for m in ("SHARED", "SCAN")[::1 if k % 2 else -1]: c = time.perf_counter(); R[m] = f.reduce(m, X[i], y[i]); t[m] = time.perf_counter() - c
                assert R["SHARED"] == R["SCAN"]; o = dict(dataset=d, n=len(i), full=q == n, draw=s, shared=t["SHARED"], scan=t["SCAN"], size=len(R["SCAN"]), load=os.getloadavg()[0]); h.write(json.dumps(o) + "\n"); h.flush(); print(d, len(i), s, f"{t['SHARED']:.3f} {t['SCAN']:.3f} ratio {t['SCAN'] / t['SHARED']:.2f} |R| {len(R['SCAN'])} load {o['load']:.2f}", flush=True)
