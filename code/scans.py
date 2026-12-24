"""Which exact scan is the fastest FA-FPR? min t-norm. S0: current SCAN. SKIP: blocks of B enemies, distance on R in groups of 4 attributes, a block
is left as soon as all its partial distances reach max_k out[k, x], a candidate is left when the block minimum reaches out[k, x].
SYM: SKIP, and every pair of two active objects is visited once. MAT: distances on R kept in memory (n^2) and updated, with the same block test."""
import sys, time, numpy as np, unit as U, frs3 as f
from numba import njit
FM = f.FM

@njit(fastmath=FM)
def skip(ZT, lo, hi, X, xc, R, cand, out, B):
    D = np.empty(B)
    for i in range(len(X)):
        x = X[i]; mb = 0.0
        for k in range(len(cand)): mb = max(mb, out[k, i])
        for c in range(len(lo)):
            if c == xc[i]: continue
            for s in range(lo[c], hi[c], B):
                n = min(B, hi[c] - s); m = 0.0; q = 0
                for e in range(n): D[e] = 0.0
                while q < len(R) and m < mb:
                    for a in R[q:q + 4]:
                        u = x[a]; col = ZT[a, s:s + n]
                        for e in range(n): D[e] = max(D[e], abs(u - col[e]))
                    q += 4; m = 9.0
                    for e in range(n): m = min(m, D[e])
                if m >= mb: continue
                ch = False
                for k in range(len(cand)):
                    b = out[k, i]
                    if m < b:
                        u = x[cand[k]]; col = ZT[cand[k], s:s + n]; b0 = b
                        for e in range(n): b = min(b, max(D[e], abs(u - col[e])))
                        if b < b0: out[k, i] = b; ch = True
                if ch:
                    mb = 0.0
                    for k in range(len(cand)): mb = max(mb, out[k, i])

@njit(fastmath=FM)
def sym(ZT, lo, hi, active, R, cand, out, B):
    """out: candidates x live positions (sorted by class); active: flags by position."""
    D = np.empty(B); nl = ZT.shape[1]; ME = np.zeros(nl); nc = len(lo)
    for p in range(nl):
        if active[p]:
            for k in range(len(cand)): ME[p] = max(ME[p], out[k, p])
    for c in range(nc):
        for d in range(c + 1, nc):
            nb = (hi[d] - lo[d] + B - 1) // B; MB = np.zeros(nb); AB = np.zeros(nb, np.bool_)
            for j in range(lo[c], hi[c]):
                if (j - lo[c]) % 128 == 0:
                    for t in range(nb):
                        s = lo[d] + t * B; m = 0.0; a_ = False
                        for p in range(s, min(s + B, hi[d])):
                            if active[p]:
                                v = 0.0
                                for k in range(len(cand)): v = max(v, out[k, p])
                                m = max(m, v); a_ = True
                        MB[t] = m; AB[t] = a_
                mx = 0.0
                if active[j]:
                    for k in range(len(cand)): mx = max(mx, out[k, j])
                for t in range(nb):
                    mb = max(mx, MB[t])
                    if mb == 0.0: continue
                    s = lo[d] + t * B; n = min(B, hi[d] - s); m = 0.0; q = 0
                    for e in range(n): D[e] = 0.0
                    while q < len(R) and m < mb:
                        for a in R[q:q + 4]:
                            u = ZT[a, j]; col = ZT[a, s:s + n]
                            for e in range(n): D[e] = max(D[e], abs(u - col[e]))
                        q += 4; m = 9.0
                        for e in range(n): m = min(m, D[e])
                    if m >= mb: continue
                    for k in range(len(cand)):
                        u = ZT[cand[k], j]; col = ZT[cand[k], s:s + n]; b = out[k, j]
                        if AB[t] and m < MB[t]:
                            o = out[k, s:s + n]
                            for e in range(n):
                                v = max(D[e], abs(u - col[e])); b = min(b, v); o[e] = min(o[e], v)
                        elif m < b:
                            for e in range(n): b = min(b, max(D[e], abs(u - col[e])))
                        if active[j]: out[k, j] = b

@njit(fastmath=FM)
def mat(M, ZTe, xa, cand, out, B):
    """M[i]: distances on R of query i to the enemies (columns of ZTe) of its class."""
    for i in range(M.shape[0]):
        mb = 0.0
        for k in range(len(cand)): mb = max(mb, out[k, i])
        for s in range(0, M.shape[1], B):
            n = min(B, M.shape[1] - s); D = M[i, s:s + n]; m = 9.0
            for e in range(n): m = min(m, D[e])
            if m >= mb: continue
            mb = 0.0
            for k in range(len(cand)):
                b = out[k, i]
                if m < b:
                    u = xa[i, cand[k]]; col = ZTe[cand[k], s:s + n]
                    for e in range(n): b = min(b, max(D[e], abs(u - col[e])))
                    out[k, i] = b
                mb = max(mb, b)

@njit(fastmath=FM)
def upd(M, z, ze):
    for i in range(M.shape[0]):
        for e in range(M.shape[1]): M[i, e] = max(M[i, e], abs(z[i] - ze[e]))

def run(mode, X, y, B=64, tau=1e-9):
    Z = f.scale(X, .25); n, d = Z.shape; cls = np.unique(y, return_inverse=True)[1].astype(np.int64); nc = cls.max() + 1; I = lambda v: np.array(v, np.int64); order = np.argsort(cls, kind="stable")
    mk = lambda e: (np.ascontiguousarray(Z[e].T), np.searchsorted(cls[e], range(nc)), np.searchsorted(cls[e], range(nc), "right")); wide = np.argsort(-Z.std(0), kind="stable")
    top = np.ones((1, n)); L = mk(order); skip(*L, Z, cls, wide[:-1], wide[-1:], top, 64); top = top[0]
    live = order; act = np.flatnonzero(top > 0); mu = np.zeros(len(act)); deg = np.where(top > 0, 0.0, top); R = []; rem = list(range(d)); MM = None
    if mode == "MAT": MM = {c: [act[cls[act] == c], live[cls[live] != c], None] for c in range(nc)}; [v.__setitem__(2, np.zeros((len(v[0]), len(v[1])))) for v in MM.values()]
    while rem and len(act):
        out = np.repeat(top[act][None], len(rem), 0)
        if mode == "SKIP": skip(*mk(live), Z[act], cls[act], I(R), I(rem), out, B)
        elif mode == "SYM":
            isa = np.zeros(n, bool); isa[act] = True; o = np.repeat(np.where(isa, top, 0.0)[live][None], len(rem), 0); sym(*mk(live), isa[live], I(R), I(rem), o, B); g_ = np.empty((len(rem), n)); g_[:, live] = o; out = np.ascontiguousarray(g_[:, act])
        else:
            pos = np.empty(n, np.int64); pos[act] = np.arange(len(act))
            for c, (q, e, M) in MM.items():
                if len(q) and len(e): o = np.ascontiguousarray(out[:, pos[q]]); mat(M, np.ascontiguousarray(Z[e].T), Z[q], I(rem), o, B); out[:, pos[q]] = o
        g = f.gains(out, mu); i = int(np.argmax(g))
        if g[i] <= tau: break
        b = rem.pop(i); R.append(b); deg[act] = out[i]; s = out[i] < top[act]; act, mu = act[s], out[i][s]; live = live[deg[live] < 1.0]
        if mode == "MAT":
            isa = np.zeros(n, bool); isa[act] = True; isl = np.zeros(n, bool); isl[live] = True
            for v in MM.values():
                if len(v[0]) and len(v[1]):
                    upd(v[2], Z[v[0], b], Z[v[1], b]); r, l = isa[v[0]], isl[v[1]]
                    if r.mean() < .9 or l.mean() < .9: v[2] = np.ascontiguousarray(v[2][r][:, l]); v[0], v[1] = v[0][r], v[1][l]
                    elif not r.all(): v[2] = v[2][r]; v[0] = v[0][r]
    return R

if __name__ == "__main__":
    f.warm(); r = np.random.default_rng(0); A = r.random((300, 6)); b = r.integers(0, 3, 300); ref = f.reduce("SCAN", A, b); assert all(run(m, A, b) == ref for m in ("SKIP", "SYM", "MAT"))
    for s in sys.argv[1:]:
        X, y, *_ = U.split(s, 1); o = []; t = time.perf_counter(); ref = f.reduce("SHARED", X, y); o.append(f"SHARED {time.perf_counter() - t:.2f}")
        t = time.perf_counter(); q = f.reduce("SCAN", X, y); o.append(f"S0 {time.perf_counter() - t:.2f}{'' if q == ref else ' DIFF'}")
        for m, B in (("SKIP", 32), ("SKIP", 64), ("SKIP", 256), ("SYM", 64), ("MAT", 64)):
            t = time.perf_counter(); q = run(m, X, y, B); o.append(f"{m}{B} {time.perf_counter() - t:.2f}{'' if q == ref else ' DIFF'}")
        print(s, len(y), X.shape[1], *o, sep=" | ", flush=True)
