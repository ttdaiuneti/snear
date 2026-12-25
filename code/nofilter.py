"""The five tables with many attributes without the limit of 100 distinct values: all numeric attributes without a missing value, training part of fold 1, main setting.
python nofilter.py      SHARED (SNEAR) and SCAN (FA-FPR+), three runs each in alternating order, every run in its own process with one thread.   Output: ../results/nofilter.jsonl"""
import json, os, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results"); sys.path.insert(0, HERE)
LIMIT = 900


def unit(p, method):
    import frs3 as f
    from sklearn.model_selection import StratifiedKFold
    with np.load(p) as z: X, y = z["X"], z["y"]
    tr = next(iter(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y)))[0]; X, y = X[tr], y[tr]; lo, hi = X.min(0), X.max(0); X = np.where(hi > lo, (X - lo) / np.where(hi > lo, hi - lo, 1.0), 0.0)
    f.warm("min"); trace = []; load = os.getloadavg()[0]; t = time.perf_counter(); R = f.reduce(method, X, y, .25, "min", trace=trace, t0=t); dt = time.perf_counter() - t
    print(json.dumps(dict(method=method, n_train=len(y), d=X.shape[1], time=dt, R=[int(a) for a in R], trace=trace, load_before=load)))


if __name__ == "__main__":
    if len(sys.argv) == 3: unit(*sys.argv[1:]); sys.exit()
    import tempfile, fetch_data as D
    from run import ENV
    tmp = tempfile.mkdtemp(); h = open(os.path.join(RES, "nofilter.jsonl"), "w")
    for s in ("scene", "madelon", "usps", "isolet", "gisette"):
        f, t = D.frame(D.MANY[s]); a = f.shape[1]; f = f.select_dtypes("number"); f = f.loc[:, f.notna().all()]; u = f.nunique().to_numpy(); X = f.to_numpy(float); y = np.unique(t, return_inverse=True)[1]
        p = os.path.join(tmp, s + ".npz"); np.savez(p, X=X, y=y); info = dict(dataset=s, columns=a, numeric=len(u), below_100=int((u < 100).sum()), min_distinct=int(u.min())); T = {"SHARED": [], "SCAN": []}; first = None
        for k in range(3):
            for m in ("SHARED", "SCAN")[::1 if k % 2 == 0 else -1]:
                try: q = subprocess.run([sys.executable, "-B", os.path.abspath(__file__), p, m], env=ENV, capture_output=True, text=True, timeout=LIMIT)
                except subprocess.TimeoutExpired: h.write(json.dumps(dict(info, method=m, rep=k, status="timeout")) + "\n"); h.flush(); print(s, m, "timeout", flush=True); continue
                if q.returncode: sys.exit(q.stderr[-800:])
                r = json.loads(q.stdout); out = r["R"], [(z[1], z[2]) for z in r["trace"]]; first = first or out; assert out == first, (s, m); T[m].append(r["time"])
                h.write(json.dumps(dict(info, rep=k, status="ok", **r)) + "\n"); h.flush()
        a, b = (float(np.median(T[m])) if T[m] else float("nan") for m in ("SHARED", "SCAN")); print(s, info, "|R|", len(first[0]), f"SNEAR {a:.3f} s  FA-FPR+ {b:.3f} s  speed-up {b / a:.2f}  same reduct and Q", flush=True)
