"""The three sampled tables of the paper at their full size: training part of fold 1, main setting, SHARED (SNEAR) and SCAN (FA-FPR+), each in its own process, one at a time.
python full.py          Output: ../results/full.jsonl (append-only, resumable). Tables are built from OpenML (fetch_data.py without the sampling step) and kept in $FULL_DATA.
frs3.py stops at n > 2^17, the condition of Proposition 6. Here only that check is lifted, so equal sums are not guaranteed by the proposition; both methods must still return the
same ordered reduct and the same Q after every step, and this is tested. Limit 900 s for the reduction, as in PROTOCOL.md: the parent process stops the unit 900 s after its clock has
started; the steps finished until then are kept and compared, and the speed-up is a lower bound."""
import json, os, subprocess, sys, time, types
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results"); DIR = os.environ.get("FULL_DATA", os.path.join(HERE, "..", "data", "full")); sys.path.insert(0, HERE)
TABLES = ("creditcard", "miniboone", "hls4ml-jets"); LIMIT = 900


class Trace(list):
    def append(self, z): list.append(self, z); print("T" + json.dumps(z), flush=True)          # kept when the unit is stopped


def engine():
    s = open(os.path.join(HERE, "frs3.py")).read(); a = "assert n <= 2 ** 17"; assert s.count(a) == 1
    m = types.ModuleType("frs3_full"); m.__file__ = os.path.join(HERE, "frs3.py"); sys.modules["frs3_full"] = m; exec(compile(s.replace(a, "assert n <= 2 ** 20"), "frs3_full", "exec"), m.__dict__); return m


def table(s):
    import pandas as pd, fetch_data as D
    f, t = D.frame(D.LARGE[s]); ok = f.notna().all(axis=1).to_numpy(); return f[ok].to_numpy(float), np.unique(t[ok], return_inverse=True)[1]


def unit(s, method):
    import resource
    from sklearn.model_selection import StratifiedKFold
    with np.load(os.path.join(DIR, s + ".npz")) as z: X, y = z["X"], z["y"]
    tr = next(iter(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y)))[0]; X, y = X[tr], y[tr]; lo, hi = X.min(0), X.max(0); X = np.where(hi > lo, (X - lo) / np.where(hi > lo, hi - lo, 1.0), 0.0)
    f = engine(); f.warm("min"); tr = Trace(); load = os.getloadavg()[0]; print("S" + json.dumps(dict(n_train=len(y), d=X.shape[1], load_before=load)), flush=True); t = time.perf_counter(); R = f.reduce(method, X, y, .25, "min", trace=tr, t0=t); dt = time.perf_counter() - t
    print(json.dumps(dict(dataset=s, method=method, status="ok", n_train=len(y), d=X.shape[1], time=dt, R=[int(a) for a in R], trace=tr, maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, load_before=load)))


def run(s, m, env):
    import threading
    p = subprocess.Popen([sys.executable, "-B", os.path.join(HERE, "full.py"), s, m], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True); late = []; timer = None; head = {}; tr = []; r = None
    for z in p.stdout:
        if z[0] == "S": head = json.loads(z[1:]); timer = threading.Timer(LIMIT, lambda: (late.append(1), p.kill())); timer.start()
        elif z[0] == "T": tr.append(json.loads(z[1:]))
        elif z[0] == "{": r = json.loads(z); timer.cancel()
    e = p.stderr.read(); p.wait()
    if r is None and not late: sys.exit(f"!!! {s} {m} rc={p.returncode} {e[-800:]}")
    return r or dict(head, dataset=s, method=m, status="timeout", time=float(LIMIT), R=None, trace=tr, maxrss_mb=None)


if __name__ == "__main__":
    if len(sys.argv) == 3: unit(*sys.argv[1:]); sys.exit()
    from run import ENV
    os.makedirs(DIR, exist_ok=True); P = os.path.join(RES, "full.jsonl"); rec = {(r["dataset"], r["method"]): r for r in map(json.loads, open(P))} if os.path.exists(P) else {}
    for s in TABLES:
        if not os.path.exists(os.path.join(DIR, s + ".npz")): X, y = table(s); np.savez(os.path.join(DIR, s + ".npz"), X=X, y=y); print(s, X.shape, flush=True)
    for m in ("SHARED", "SCAN"):
        for s in TABLES:
            if (s, m) in rec: continue
            r = run(s, m, ENV); r["at"] = time.strftime("%F %T"); rec[s, m] = r
            with open(P, "a") as h: h.write(json.dumps(r) + "\n")
            print(r["at"], s, m, r["status"], r["n_train"], f"{r['time']:.2f} s", len(r["trace"]) - 1, "steps", len(r["R"] or []), "of", r["d"], round(r["maxrss_mb"] or 0), "MB load", round(r["load_before"], 2), flush=True)
            if (s, "SHARED") in rec and (s, "SCAN") in rec:
                a, b = rec[s, "SHARED"], rec[s, "SCAN"]; q = lambda r: [(z[1], z[2]) for z in r["trace"]]; k = len(b["trace"]); assert a["status"] == "ok"; print(s, "same reduct", a["R"] == b["R"] if b["R"] else "-", "same Q in", k, "rows", q(a)[:k] == q(b), "speed-up", "" if b["status"] == "ok" else ">", round(b["time"] / a["time"], 2), flush=True)
    print("finished", flush=True)
