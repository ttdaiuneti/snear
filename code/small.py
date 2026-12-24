"""The five tables with 6 to 10 attributes that were used to choose the parameters (tune.py), measured like the main block: SHARED, TREE, SCAN on five folds and PLAIN on fold 1,
each unit in its own process, random order within a fold.   python small.py      Output: ../results/small.jsonl"""
import json, os, random, subprocess, sys, time
from run import ENV, HERE, RES
P = os.path.join(RES, "small.jsonl"); done = {(r["dataset"], r["fold"], r["method"]) for r in map(json.loads, open(P))} if os.path.exists(P) else set(); red = {}
for f in range(1, 6):
    units = [(s, m) for s in ("mammography", "run-or-walk", "htru2", "magic-telescope", "fried") for m in ("SHARED", "TREE", "SCAN") + (("PLAIN",) if f == 1 else ())]; random.Random(f).shuffle(units)
    for s, m in units:
        if (s, f, m) in done: continue
        p = subprocess.run([sys.executable, "-B", os.path.join(HERE, "unit.py"), s, str(f), m, "0.25", "min", "900"], env=ENV, capture_output=True, text=True); L = [z for z in p.stdout.splitlines() if z.startswith("{")]
        if not L: sys.exit(f"!!! {s} {m} rc={p.returncode} {p.stderr[-500:]}")
        r = json.loads(L[-1]); r["at"] = time.strftime("%F %T")
        if r["status"] == "ok": assert red.setdefault((s, f), r["R"]) == r["R"], (s, f, m)
        with open(P, "a") as h: h.write(json.dumps(r) + "\n")
        print(r["at"], s, f, m, r["status"], f"{r['time']:.3f}", len(r.get("R", [])), "of", r["d"], round(r["maxrss_mb"]), "MB", flush=True)
