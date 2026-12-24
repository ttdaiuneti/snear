"""Two more ideas for the scan: sorting at the first step (now in SCAN), and a warm start that reads the previous nearest enemy of each object first.   python scans3.py TABLE..."""
import sys, time, numpy as np, frs3 as f, unit as U
from numba import njit

@njit(fastmath=f.FM)
def warm(Z, act, ne, R, cand, out):
    for i in range(len(act)):
        x = Z[act[i]]; e = Z[ne[i]]; d = 0.0
        for a in R: d = max(d, abs(x[a] - e[a]))
        for k in range(len(cand)): out[k, i] = min(out[k, i], max(d, abs(x[cand[k]] - e[cand[k]])))

@njit(fastmath=f.FM)
def nearest(ZT, lo, hi, X, xc, R, mu, ne, ids):
    """An enemy at distance mu[i] on R for every active object (known value, so the search stops at the first one)."""
    D = np.empty(32)
    for i in range(len(X)):
        x = X[i]; done = False
        for c in range(len(lo)):
            if c == xc[i] or done: continue
            for s in range(lo[c], hi[c], 32):
                n = min(32, hi[c] - s); D[:n] = 0.0
                for a in R:
                    for e in range(n): D[e] = max(D[e], abs(x[a] - ZT[a, s + e]))
                for e in range(n):
                    if D[e] <= mu[i]: ne[i] = ids[s + e]; done = True; break
                if done: break

def run(X, y, tau=1e-9):
    k = f.K["min"]; Z = f.scale(X, .25); n, m = Z.shape; cls = np.unique(y, return_inverse=True)[1].astype(np.int64); cs = range(cls.max() + 1); I = lambda v: np.array(v, np.int64); wide = np.argsort(-Z.std(0), kind="stable"); t_ne = 0.0
    def idx(live): e = live[np.argsort(cls[live], kind="stable")]; c = cls[e]; return e, np.ascontiguousarray(Z[e].T), np.searchsorted(c, cs), np.searchsorted(c, cs, "right")
    live = np.arange(n); e, ZT, lo, hi = idx(live); top = np.ones((1, n)); k["scan"](ZT, lo, hi, Z, cls, I(wide[:-1]), I(wide[-1:]), top); top = top[0]; act = np.flatnonzero(top > 0); mu = np.zeros(len(act)); deg = np.zeros(n); R = []; rem = list(range(m))
    while rem and len(act) and deg.sum() < top.sum():
        out = np.repeat(top[act][None], len(rem), 0)
        if not R:
            for a in rem: o = top.copy(); f.one_attr(Z[:, a], cls, np.argsort(Z[:, a], kind="stable"), o); out[a] = o[act]
        else:
            e, ZT, lo, hi = idx(live); t = time.perf_counter(); ne = np.zeros(len(act), np.int64); nearest(ZT, lo, hi, Z[act], cls[act], I(R), mu, ne, e); t_ne += time.perf_counter() - t
            warm(Z, act, ne, I(R), I(rem), out); k["scan"](ZT, lo, hi, Z[act], cls[act], I(R), I(rem), out)
        g = f.gains(out, mu); i = int(np.argmax(g))
        if g[i] <= tau: break
        b = rem.pop(i); R.append(b); deg[act] = out[i]; s = out[i] < top[act]; act, mu = act[s], out[i][s]; live = live[deg[live] < 1.0]
    return R, t_ne

if __name__ == "__main__":
    f.warm(); r = np.random.default_rng(0); run(r.random((300, 5)), r.integers(0, 2, 300))
    for s in sys.argv[1:]:
        X, y, *_ = U.split(s, 1); t = time.perf_counter(); a = f.reduce("SCAN", X, y); ta = time.perf_counter() - t; t = time.perf_counter(); b, tn = run(X, y); tb = time.perf_counter() - t
        print(f"{s:26s} SCAN {ta:7.2f}  warm start {tb:7.2f}, of which finding the enemies {tn:6.2f} (at best {tb - tn:6.2f}){'' if a == b else '  DIFF'}", flush=True)
