"""Does FA-FPR+ (SCAN) become faster if it stores the distances on R?   python scans4.py TABLE...   (fold 1, FRS-min, sigma 0.25)
MAT is SCAN with one change: from the first step at which the matrix of the unsaturated pairs needs at most 16 GB, the distances on R are kept in memory, updated with each new
attribute and reduced with the sets of active objects and unsaturated enemies. The sorted first step, the block size 32 and the block test are those of SCAN."""
import os, sys, time, numpy as np, frs3 as f, unit as U
from scans import mat, upd

def run(X, y, tau=1e-9, B=32, store=f.STORE):
    k = f.K["min"]; Z = f.scale(X, .25); n, m = Z.shape; cls = np.unique(y, return_inverse=True)[1].astype(np.int64); cs = range(cls.max() + 1); I = lambda v: np.array(v, np.int64); wide = np.argsort(-Z.std(0), kind="stable"); gb = 0.0
    def idx(live): e = live[np.argsort(cls[live], kind="stable")]; c = cls[e]; return np.ascontiguousarray(Z[e].T), np.searchsorted(c, cs), np.searchsorted(c, cs, "right")
    live = np.arange(n); top = np.ones((1, n)); k["scan"](*idx(live), Z, cls, I(wide[:-1]), I(wide[-1:]), top); top = top[0]; act = np.flatnonzero(top > 0); mu = np.zeros(len(act)); deg = np.zeros(n); R = []; rem = list(range(m)); MM = None; at = None
    while rem and len(act) and deg.sum() < top.sum():
        out = np.repeat(top[act][None], len(rem), 0)
        if not R:
            for a in rem: o = top.copy(); f.one_attr(Z[:, a], cls, np.argsort(Z[:, a], kind="stable"), o); out[a] = o[act]
        else:
            if MM is None and 8 * sum(int((cls[act] == c).sum()) * int((cls[live] != c).sum()) for c in cs) <= store:
                MM = []; at = len(R) + 1
                for c in cs:
                    q, e = act[cls[act] == c], live[cls[live] != c]
                    if len(q) and len(e):
                        M = np.zeros((len(q), len(e))); gb += M.nbytes / 1e9
                        for a in R: upd(M, Z[q, a], Z[e, a])
                        MM.append([q, e, M])
            if MM is None: k["scan"](*idx(live), Z[act], cls[act], I(R), I(rem), out)
            else:
                pos = np.empty(n, np.int64); pos[act] = np.arange(len(act))
                for q, e, M in MM: o = np.ascontiguousarray(out[:, pos[q]]); mat(M, np.ascontiguousarray(Z[e].T), Z[q], I(rem), o, B); out[:, pos[q]] = o
        g = f.gains(out, mu); i = int(np.argmax(g))
        if g[i] <= tau: break
        b = rem.pop(i); R.append(b); deg[act] = out[i]; s = out[i] < top[act]; act, mu = act[s], out[i][s]; live = live[deg[live] < 1.0]
        if MM is not None:
            isa = np.zeros(n, bool); isa[act] = True; isl = np.zeros(n, bool); isl[live] = True; new = []
            for q, e, M in MM:
                r, l = isa[q], isl[e]
                if not r.any() or not l.any(): continue
                if l.mean() < .9: M = np.ascontiguousarray(M[r][:, l]); q, e = q[r], e[l]
                elif not r.all(): M = M[r]; q = q[r]
                upd(M, Z[q, b], Z[e, b]); new.append([q, e, M])
            MM = new
    return R, at, gb

if __name__ == "__main__":
    f.warm(); r = np.random.default_rng(0)
    for s in range(60):
        n, d, c = r.integers(20, 300), r.integers(2, 9), r.integers(2, 5); A = r.random((n, d)); A = np.round(A, 1) if s % 2 else A; b = r.integers(0, c, n); assert run(A, b, store=f.STORE if s % 3 else 8 * n * n / 8)[0] == f.reduce("SCAN", A, b)
    for s in sys.argv[1:]:
        X, y, *_ = U.split(s, 1); t = time.perf_counter(); a = f.reduce("SCAN", X, y); ta = time.perf_counter() - t; t = time.perf_counter(); b, at, gb = run(X, y); tb = time.perf_counter() - t
        print(f"{s} SCAN {ta:.3f} MAT {tb:.3f} ratio {ta / tb:.3f} matrix from step {at} {gb:.2f} GB {'same' if a == b else 'DIFF'} load {os.getloadavg()[0]:.2f}", flush=True)
