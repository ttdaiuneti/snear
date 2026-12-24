"""Runs the blocks of PROTOCOL.md, one unit at a time, append-only and resumable.   python run.py BLOCK...   (main std luk parts sens)
Output: ../results/BLOCK.jsonl and BLOCK.manifest.json (hashes of the code, the plan and the data, settings, versions). A block is resumed only under an
identical manifest, and every unit reports the hash of the code it ran and of the data it loaded. Stops on an error or when two methods return different reducts or traces."""
import json, os, platform, subprocess, sys, time
from importlib.metadata import version
from unit import sha
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "..", "results"); OUTDIR = os.environ.get("RESULTS", RES)
MAIN = ["electrical-grid-stability", "eeg-eye-state", "house-16h", "internet-firewall", "creditcard", "gas-drift", "hls4ml-jets", "numerai28-6", "miniboone", "jannis", "vehicle-sensit"]; MANY = ["scene", "madelon", "usps", "isolet", "gisette"]
M = ("SHARED", "TREE", "SCAN"); ALL = M + ("PLAIN",); ONCE = ("PLAIN",); INF = "cost=1e18"
S = lambda **o: ("SHARED", tuple(f"{k}={v}" for k, v in o.items()))
BLOCKS = dict(main=(MAIN + MANY, range(1, 6), "0.25", "min", [(m, ()) for m in ALL]), std=(MAIN, (1,), "std", "min", [(m, ()) for m in M]), luk=(MAIN, (1,), "0.25", "luk", [(m, ()) for m in M]),
              parts=(MAIN + MANY, (1,), "0.25", "min", [("SHARED", ()), S(keep=0), ("SHARED", (INF,)), ("SHARED", ("keep=0", INF))]), sens=(MAIN + MANY, (1,), "0.25", "min", [("SHARED", ())] + [S(leaf=v) for v in (32, 128)] + [S(keep=v) for v in (16, 256)] + [S(cost=v) for v in (350, 5600)]))
ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1", PYTHONWARNINGS="ignore"); LIMIT = os.environ.get("LIMIT", "900")


def manifest(name):
    tables, folds, sg, tn, cfgs = BLOCKS[name]; here = lambda f: os.path.join(HERE, f)
    return dict(code=sha(here("frs3.py"), here("unit.py")), files={f: sha(here(f)) for f in ("frs3.py", "unit.py", "run.py", "../PROTOCOL.md")}, data={s: sha(os.path.join(HERE, "..", "data", s + ".npz")) for s in tables},
                block=name, tables=tables, folds=list(folds), sigma=sg, tnorm=tn, configs=[[m, list(o)] for m, o in cfgs], fold1_only=list(ONCE), limit=LIMIT, python=platform.python_version(), system=platform.platform(), machine=platform.machine(),
                packages={p: version(p) for p in ("numpy", "scipy", "numba", "llvmlite", "scikit-learn")})


def lock(name):
    """Writes the manifest of a new block; stops when an existing one is different."""
    new = manifest(name); mp = os.path.join(OUTDIR, name + ".manifest.json"); rp = os.path.join(OUTDIR, name + ".jsonl")
    if os.path.exists(mp):
        old = json.load(open(mp)); diff = [k for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)]
        if diff: sys.exit(f"!!! {name}: the manifest has changed in {diff}; use a new RESULTS directory")
    elif os.path.exists(rp): sys.exit(f"!!! {name}: results without a manifest")
    else: json.dump(new, open(mp, "w"), indent=1)
    return new


def check(name, r, man, have):
    """The unit belongs to the block. If it ran, it carries the code hash and the data hash of the manifest; it is skipped only when the same
    method was stopped at the time limit on fold 1 of the table."""
    s, f, m, o = r["dataset"], r["fold"], r["method"], r["config"]
    if s not in man["tables"] or f not in man["folds"] or [m, o] not in man["configs"] or (f > 1 and m in man["fold1_only"]): sys.exit(f"!!! {name} {s} {f} {m} {o}: not in the block")
    if r["status"] == "skipped-after-fold1":
        if f == 1 or have[s, 1, m, tuple(o)]["status"] != "timeout": sys.exit(f"!!! {name} {s} {f} {m} {o}: skipped without a timeout on fold 1")
        return
    if r["status"] not in ("ok", "timeout") or r.get("code") != man["code"] or r.get("data_sha") != man["data"][r["dataset"]]: sys.exit(f"!!! {name} {r['dataset']} {r['fold']} {r['method']}: status, code or data differ from the manifest")


def block(name):
    man = lock(name)
    tables, folds, sg, tn, every = BLOCKS[name]; path = os.path.join(OUTDIR, name + ".jsonl"); key = lambda r: (r["dataset"], r["fold"], r["method"], tuple(r["config"])); have = {key(r): r for r in map(json.loads, open(path))} if os.path.exists(path) else {}
    for r in have.values(): check(name, r, man, have)
    for f in folds:                                      # fold 1 of every table first
        cfgs = [c for c in every if f == 1 or c[0] not in ONCE]
        for s in tables:
            for m, o in cfgs:
                k = (s, f, m, o)
                if k in have: continue
                if f > 1 and have[s, 1, m, o]["status"] != "ok": r = dict(dataset=s, fold=f, method=m, status="skipped-after-fold1")
                else:
                    p = subprocess.run([sys.executable, "-B", os.path.join(HERE, "unit.py"), s, str(f), m, sg, tn, LIMIT, *o], env=ENV, capture_output=True, text=True); L = [z for z in p.stdout.splitlines() if z.startswith("{")]
                    if not L: sys.exit(f"!!! error {name} {k} rc={p.returncode} {p.stderr[-500:]}")
                    r = json.loads(L[-1])
                r.update(block=name, config=list(o), at=time.strftime("%F %T")); check(name, r, man, have); have[k] = r          # checked before it is written
                with open(path, "a") as h: h.write(json.dumps(r) + "\n")
                if "time" in r: print(time.strftime("%H:%M:%S"), name, s, f, m, *o, r["status"], round(r["time"], 2), len(r.get("R", [])), round(r["maxrss_mb"]), "MB", flush=True)
            done = [have[s, f, m, o] for m, o in cfgs if have[s, f, m, o]["status"] == "ok"]
            if len({tuple(r["R"]) for r in done}) > 1: sys.exit(f"!!! reducts differ {name} {s} fold {f}")
            for m, o in cfgs:
                if have[s, f, m, o].get("trace") == []: print(f"no common trace: {name} {s} {f} {m} (stopped before Q(C) was known)", flush=True)
            n = min((len(r["trace"]) for r in [have[s, f, m, o] for m, o in cfgs] if r.get("trace")), default=0); T = {tuple((a[1], a[2]) for a in have[s, f, m, o]["trace"][:n]) for m, o in cfgs if have[s, f, m, o].get("trace")}
            if len(T) > 1: sys.exit(f"!!! traces differ {name} {s} fold {f}")          # attributes and Q(R) agree bit for bit, also for a method that was stopped


if __name__ == "__main__":
    for b in sys.argv[1:]: block(b)
    for b in sys.argv[1:]: lock(b)          # code, plan and data are still the same at the end
