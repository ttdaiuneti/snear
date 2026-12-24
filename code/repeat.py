"""Repeated timing in random order: fold 1 of the 16 tables, main setting, three rounds. In every round the 48 units (SHARED, SCAN and MAT on each table) run in a new random
order, each in its own process, one at a time. MAT is SCAN with stored distances (scans4.py); its peak memory is recorded here.   python repeat.py
Output: ../results/repeat.jsonl (append-only, resumable). The reducts are compared with those of results/main.jsonl."""
import json, os, random, resource, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results"); sys.path.insert(0, HERE)

if len(sys.argv) > 1:                                      # one MAT unit:  python repeat.py TABLE
    import unit as U, frs3 as f, scans4 as S
    X, y, *_ = U.split(sys.argv[1], 1); f.warm(); S.run(X[:300], y[:300]); t = time.perf_counter(); R, at, gb = S.run(X, y); dt = time.perf_counter() - t
    print(json.dumps(dict(dataset=sys.argv[1], fold=1, method="MAT", status="ok", time=dt, R=[int(a) for a in R], matrix_from=at, maxrss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20))); sys.exit()

from run import MAIN, MANY, ENV
P = os.path.join(RES, "repeat.jsonl"); done = {(r["round"], r["dataset"], r["method"]) for r in map(json.loads, open(P))} if os.path.exists(P) else set()
ref = {r["dataset"]: r["R"] for r in map(json.loads, open(os.path.join(RES, "main.jsonl"))) if r["fold"] == 1 and r["method"] == "SHARED"}
for k in (1, 2, 3):
    units = [(s, m) for s in MAIN + MANY for m in ("SHARED", "SCAN", "MAT")]; random.Random(k).shuffle(units)
    for i, (s, m) in enumerate(units):
        if (k, s, m) in done: continue
        c = [os.path.join(HERE, "repeat.py"), s] if m == "MAT" else [os.path.join(HERE, "unit.py"), s, "1", m, "0.25", "min", "1800"]; load = os.getloadavg()[0]
        p = subprocess.run([sys.executable, "-B", *c], env=ENV, capture_output=True, text=True); L = [z for z in p.stdout.splitlines() if z.startswith("{")]
        if not L: sys.exit(f"!!! {s} {m} rc={p.returncode} {p.stderr[-500:]}")
        r = json.loads(L[-1]); r.pop("trace", None); assert r["status"] == "ok" and r["R"] == ref[s], (s, m); r.update(round=k, position=i, load_before=load, at=time.strftime("%F %T"))
        with open(P, "a") as h: h.write(json.dumps(r) + "\n")
        print(r["at"], k, i, s, m, f"{r['time']:.3f}", round(r["maxrss_mb"]), "MB load", round(load, 2), flush=True)
