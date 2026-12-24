"""One timed unit in its own process.   python unit.py TABLE FOLD METHOD SIGMA TNORM [LIMIT] [name=value of leaf, keep, cost, store]"""
import hashlib, io, json, os, resource, signal, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "..", "data"); sys.path.insert(0, HERE)
import numpy as np, frs3 as f


def sha(*paths):
    h = hashlib.sha256()
    for p in paths: h.update(open(p, "rb").read())
    return h.hexdigest()


SEEN = {}          # SHA256 of the bytes from which each table was loaded


def load(slug):
    p = os.path.join(DATA, slug + ".npz"); raw = open(p if os.path.exists(p) else os.path.join(DATA, "dev", slug + ".npz"), "rb").read(); SEEN[slug] = hashlib.sha256(raw).hexdigest(); 
    with np.load(io.BytesIO(raw)) as z: return z["X"], z["y"]          # data/dev: only for tune.py


def split(slug, fold):
    """Training and test part of a stratified 5-fold split (shuffled, seed 0), both scaled with the minimum and maximum of the training part."""
    from sklearn.model_selection import StratifiedKFold
    X, y = load(slug); tr, te = list(StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y))[fold - 1]
    lo, hi = X[tr].min(0), X[tr].max(0); s = np.where(hi > lo, hi - lo, 1.0); g = lambda A: np.where(hi > lo, (A - lo) / s, 0.0); return g(X[tr]), y[tr], g(X[te]), y[te]


if __name__ == "__main__":
    code = sha(os.path.join(HERE, "frs3.py"), os.path.join(HERE, "unit.py"))                       # code and data_sha are compared with the manifest by run.py
    slug, fold, m, sg, tn = sys.argv[1:6]; limit = int(sys.argv[6]) if len(sys.argv) > 6 else 900; opt = {k: float(v) if k in ("cost", "store") else int(v) for k, v in (a.split("=") for a in sys.argv[7:])}; X, y, *_ = split(slug, int(fold)); f.warm(tn); tr = []
    rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** (20 if sys.platform == "darwin" else 10)              # MB

    def stop(*_):
        if R is not None: return                                                                    # finished just before the limit
        print(json.dumps(dict(rec, status="timeout", time=time.perf_counter() - t, trace=tr, maxrss_mb=rss())), flush=True); os._exit(0)
    rec = dict(dataset=slug, fold=int(fold), method=m, sigma=sg, tnorm=tn, n_train=len(y), d=X.shape[1], options=opt, code=code, data_sha=SEEN[slug]); R = None; signal.signal(signal.SIGALRM, stop); signal.alarm(limit); t = time.perf_counter()
    R = f.reduce(m, X, y, sg if sg == "std" else float(sg), tn, trace=tr, t0=t, **opt); dt = time.perf_counter() - t; signal.alarm(0)
    print(json.dumps(dict(rec, status="ok", time=dt, R=[int(a) for a in R], trace=tr, maxrss_mb=rss())))
